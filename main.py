import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def solve_QP(T, h0, eta_c, eta_d, c, d):
    h = cp.Variable(T+1)
    y_B = cp.Variable(T)
    y_S = cp.Variable(T)
    x_B = cp.Variable(T)
    x_S = cp.Variable(T)

    constraints = [
        h[0] == h0,
        h >= 0, h <= h_max,
        x_B >= 0, x_S >= 0,
        y_B >= 0, y_S >= 0
    ]

    cost = 0

    for t in range(T):
        constraints.append(h[t+1] == h[t] + eta_c*x_B[t] - eta_d*x_S[t])
        constraints.append(y_B[t] - y_S[t] == x_B[t] - x_S[t] + a[t])
        cost += c[t] * cp.square(y_B[t]) + d[t] * cp.square(y_S[t])

    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.CLARABEL)

    net_charge = x_B.value - x_S.value
    net_power = y_B.value - y_S.value

    return prob.value, h.value, net_power, net_charge 

def solve_adp(h_max, h0, T, eta_c, eta_d, a, c, d, N=100):
    grid = np.linspace(0, h_max, N+1)
    J = np.zeros(N+1)
    policy = np.zeros((T, N+1), dtype=int)

    # Backwards pass
    for t in range(T-1, -1, -1):
        J_next = np.copy(J)
        
        block_size = 1000   # Divide the matrix into block to manage memory
        for i in range(0, N+1, block_size):
            end_idx = min(i + block_size, N+1)

            h_prev_block = grid[i:end_idx].reshape(-1, 1)
            h_next = grid.reshape(1, -1)

            delta_h = h_next - h_prev_block

            x_B = np.where(delta_h >= 0, delta_h/eta_c, 0)
            x_S = np.where(delta_h < 0, -delta_h/eta_d, 0)

            net_power = x_B - x_S + a[t]

            cost = np.where(net_power >= 0, c[t]*(net_power**2), d[t]*(net_power**2))
            total_cost = cost + J_next

            min_idx = np.argmin(total_cost, axis=1)
            J[i:end_idx] = total_cost[np.arange(end_idx - i), min_idx]
            policy[t, i:end_idx] = min_idx

    # Forward pass to retrieve solution
        
    h_sol = np.zeros(T+1)
    h_sol[0] = h0
    x_B = np.zeros(T)
    x_S = np.zeros(T)
    net_power = np.zeros(T)
    obj = 0
    curr_idx = np.argmin(np.abs(grid - h0))

    for t in range(T):
        next_idx = policy[t, curr_idx]
        h_sol[t+1] = grid[next_idx]

        delta_h = h_sol[t+1] - h_sol[t]
        x_B[t] = delta_h/eta_c if delta_h >= 0 else 0.0
        x_S[t] = -delta_h/eta_d if delta_h < 0 else 0.0

        net_power[t] = x_B[t] - x_S[t] + a[t]

        if net_power[t] >= 0:
            obj += c[t]*(net_power[t]**2)
        else:
            obj += d[t]*(net_power[t]**2)

        curr_idx = next_idx
    
    net_charge = x_B - x_S

    return obj, h_sol, net_power, net_charge


if __name__ == "__main__":

    # ---------------------------------------------------------
    #  Model for optimal power trading
    #  Data needed is:
    #   - Bid price
    #   - Ask price
    #   - Power demand
    # ---------------------------------------------------------
    # Fetch data

    file_name = 'Data.xlsx'
    df = pd.read_excel(file_name)
    
    T = 24                      # Time horizon
    c = df['Ask'].values[:T] 
    d = df['Bid'].values[:T]
    a = df['Demand'].values[:T] 
    eta_c = 0.9                     # Charging inefficiency
    eta_d = 1.1                     # Discharge inefficieny

    # Battery Constraints.
    h_max = 10.0
    h0 = 0

    # --- QP Solution ---
    obj_QP, h_QP, net_power_QP, net_charge_QP = solve_QP(T, h0, eta_c, eta_d, c, d)

    # ---------------------------------------------------------
    #  Convergence Study
    # ---------------------------------------------------------
    print("Running Convergence Study...")
    N_list = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
    dp_costs = []

    for n in N_list:
        obj_DP, _, _, _ = solve_adp(h_max, h0, T, eta_c, eta_d, a, c, d, n)
        dp_costs.append(obj_DP)
        print(f"N = {n:<6} | DP Cost: {obj_DP:.2f}")

    
    convergence_df = pd.DataFrame({
        'Grid_Size_N': N_list,
        'DP_Cost': dp_costs
    })
    convergence_df['QP_Exact_Cost'] = obj_QP 
    convergence_df.to_csv("convergence_results.csv", index=False)
    print("Saved convergence_results.csv")

    plt.figure(figsize=(10, 6))
    plt.plot(N_list, dp_costs, marker='o', color='blue', label='DP Cost')
    plt.axhline(obj_QP, color='red', linestyle='--', label=f'QP Exact ({obj_QP:.2f})')
    plt.xlabel('Grid Size (N)')
    plt.ylabel('Objective Function Cost')
    plt.title('Convergence of Approximative DP to Exact QP')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("convergence_plot.png", dpi=300)
    plt.close()

    optimality_gaps = [cost - obj_QP for cost in dp_costs]

    # log-log
    plt.figure(figsize=(10, 6))
    plt.plot(N_list, optimality_gaps, marker='s', color='purple', label='Optimality Gap')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Grid Size (N)')
    plt.ylabel('Absolute Difference (DP Cost - QP Cost)')
    plt.title('Optimality Gap vs Grid Size')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("optimality_gap_plot_logscale.png", dpi=300)
    plt.close()


    # ---------------------------------------------------------
    #  One Week Optimization
    # ---------------------------------------------------------

    print("Running 1-Week Optimization...")
    T_week = 24*7
    c_w = df['Ask'].values[:T_week] 
    d_w = df['Bid'].values[:T_week]
    a_w = df['Förbrukning'].values[:T_week] 
    dates = pd.to_datetime(df['Datum'].values[:T_week])

    obj_w, h_w, net_power_w, net_charge_w = solve_adp(h_max, h0, T_week, eta_c, eta_d, a_w, c_w, d_w, N=50000)

    week_df = pd.DataFrame({
        'Datetime': dates,
        'Ask_Price': c_w,
        'Bid_Price': d_w,
        'Demand': a_w,
        'Battery_State_Start_of_Hour': h_w[:-1], 
        'Net_Power_Grid': net_power_w,
        'Net_Charge_Battery': net_charge_w
    })
    
    week_df.to_csv("week_operation_results.csv", index=False)
    print("Saved week_operation_results.csv")
    
    # Split arrays into positive and negative for grid power bars
    power_pos = np.maximum(0, df['Net_Power_Grid'])
    power_neg = np.minimum(0, df['Net_Power_Grid'])

    # 2. Setup the figure
    fig, ax1 = plt.subplots(figsize=(15, 8))

    # --- BOTTOM SECTION: Power, Demand & Battery State (ax1) ---
    bar_width = 45 / (24 * 60) # 45 minutes wide so they sit nicely under the lines

    # A. Battery Level (Filled Background Area)
    ax1.fill_between(dates, 0, df['Battery_State'], color='dodgerblue', alpha=0.2, label='Battery Level (kWh)')

    # B. Grid Power (Bars)
    ax1.bar(dates, power_pos, width=bar_width, color='red', alpha=0.7, label='Grid Buy (>0)')
    ax1.bar(dates, power_neg, width=bar_width, color='green', alpha=0.7, label='Grid Sell (<0)')

    # C. Demand (Line)
    ax1.plot(dates, df['Demand'], color='black', linewidth=2, label='House Demand (kW)')

    ax1.set_ylabel('Power (kW) / Energy (kWh)', color='black', fontweight='bold')
    ax1.set_xlabel('Time of Day', fontweight='bold')
    ax1.axhline(0, color='black', linewidth=1) 

    # Dynamically set ax1 limits to keep this strictly in the bottom half
    max_bottom = max(power_pos.max(), df['Demand'].max(), df['Battery_State'].max())
    min_bottom = power_neg.min()
    ax1.set_ylim(min_bottom * 1.2, max_bottom * 2.5) # The 2.5 multiplier forces it down

    # --- TOP SECTION: Prices (ax2) ---
    ax2 = ax1.twinx()
    ax2.plot(dates, df['Ask_Price'], color='black', linewidth=1.5, label='Ask Price (Buy)')
    ax2.plot(dates, df['Bid_Price'], color='gray', linewidth=1.5, linestyle='--', label='Bid Price (Sell)')

    ax2.set_ylabel('Price (Öre/kWh)', color='gray', fontweight='bold')

    # Dynamically set ax2 limits to keep prices strictly in the top half
    max_price = df['Ask_Price'].max()
    ax2.set_ylim(-max_price * 0.8, max_price * 1.1) # The negative lower limit forces it up

    # --- FORMATTING ---
    # Combine legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', ncol=3, 
            bbox_to_anchor=(0.01, 0.98), facecolor='white', framealpha=0.9)

    # Format X-axis dates
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
    fig.autofmt_xdate(rotation=0, ha='center') 

    plt.title('1-Week Operation: Market Prices, House Demand, and Battery Management', fontsize=14, pad=15)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save and show
    plt.savefig("week_plot_comprehensive.png", dpi=300)
    plt.show()