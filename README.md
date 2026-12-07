# Quantum-Adaptive Warehouse Optimization

**A Hybrid Quantum–Classical Approach to Warehouse Slotting & Inventory Optimization**



## 1. Problem Statement

Warehouses handle numerous products with changing demand, storage requirements, and order patterns. Inefficient product placement can increase picking distance, handling time, congestion, and operational costs.

The challenge is to determine **where each product should be stored and how picking can be optimized**, while considering multiple constraints simultaneously.

## 2. How Quantum Computing Helps

Warehouse slotting is a combinatorial optimization problem.

Our approach models it as a **Quadratic Assignment Problem (QAP)** and transforms it into a **QUBO** formulation.

Using **Qiskit and QAOA**, the proposed quantum-assisted optimizer explores candidate product-location assignments to minimize combined operational costs.

A hybrid approach is used:
- Classical computing handles data processing, demand and affinity analysis.
- Quantum optimization addresses the combinatorial optimization model.
- Classical evaluation checks the resulting configurations.

## 3. Proposed Solution

We propose a cost-aware, adaptive warehouse optimization system.

**Workflow:**

1. **Warehouse Data:** Collect orders, inventory, SKU details, demand, capacity and storage constraints.
2. **Classical Processing:** Analyse demand, product affinity and warehouse requirements.
3. **QAP → QUBO:** Formulate the product-to-location assignment problem.
4. **Quantum Optimization:** Apply QAOA/Qiskit or a suitable hybrid solver to generate candidate configurations.
5. **Optimized Plan:** Recommend product locations and picking sequences.
6. **Cost-Aware Re-Slotting:** Compare expected picking benefits against inventory movement costs. Move products only when the expected benefit justifies the move.
7. **Performance Evaluation:** Measure picking distance, time, storage utilization and re-slotting effort.

## 4. Key Features

- **Demand-aware:** Adapts to changing product demand.
- **Affinity-aware:** Considers frequently co-ordered products.
- **Constraint-aware:** Considers capacity, weight and storage requirements.
- **Quantum-assisted:** Uses QAP/QUBO-based optimization.
- **Cost-aware:** Avoids unnecessary inventory movements.
- **Adaptive:** Supports repeated optimization using updated warehouse data.

## 5. Technology Stack

- Python
- Qiskit
- QAOA
- Streamlit
- Plotly
- NetworkX

## 6. Expected Impact

- Reduced picking distance and handling effort.
- Improved product placement.
- Better warehouse space utilization.
- Reduced unnecessary inventory movements.
- Exploration of quantum optimization in logistics.

Performance will be evaluated against classical optimization baselines.

## 7. Future Scope

- Real-time warehouse data integration.
- Larger warehouse optimization problems.
- Automated picking and multi-robot coordination.
- Real quantum hardware benchmarking.
- Multi-warehouse optimization.

## Conclusion

Our project explores how hybrid quantum–classical optimization can make warehouse slotting more adaptive, efficient and cost-aware.


# Prototype Explanation
## Quantum Warehouse Slotting Optimizer: Before (ABC) vs After (QUBO)**

An interactive Streamlit application comparing classical **ABC Velocity Slotting** with **QUBO (Quadratic Unconstrained Binary Optimization)** on a **20 × 20 grid (400 storage slots)** with **100 SKUs**.

---

## 🚀 Key Highlights & Capabilities

- **20 × 20 Warehouse Topology (400 Slots)**:
  - 100 Active Stock Keeping Units (SKUs)
  - 300 Expansion / Empty bays
  - Input/Output Loading Dock (Depot) located at bay `(0, 0)`

- **Left Tab: 📦 Before Warehouse (ABC Slotting Heuristic)**:
  - Classical Pareto slotting: Class A (top 20 SKUs = ~70% volume), Class B (30 SKUs = ~20%), Class C (50 SKUs = ~10%).
  - Sorted strictly by orthogonal Manhattan distance to the I/O Depot.
  - Highlights the core flaw: **Affinity blindness** (frequently co-ordered items end up split across opposite ends of the warehouse).

- **Right Tab: ⚛️ After Warehouse (QUBO Optimized Slotting)**:
  - Formulated as a **Quadratic Assignment Problem (QAP)** in QUBO form:
    $$\min_{x} \quad H(x) = w_1 \sum_{i, s} v_i d(s, \text{depot}) x_{i, s} + w_2 \sum_{i < j, s \neq s'} A_{ij} d(s, s') x_{i, s} x_{j, s'} + \text{Penalties}$$
  - Solved using fast Quantum-Inspired Simulated Annealing with $O(\text{deg})$ state transition delta evaluations.
  - Generates compact co-location clusters for complementary SKUs near the depot.

- **Interactive Features**:
  - **SKU & Bundle Inspector**: Select any SKU to highlight its location and inspect the physical connection lines to its top co-ordered companion SKUs.
  - **Live Order Route Simulation**: Simulates a picker route from Depot $\to$ items in order $\to$ Depot, showing the exact walking path comparison.
  - **Sub-QUBO Matrix Heatmap**: Live inspection of the algebraic $Q$ matrix ($x^T Q x$) for quantum annealers (such as D-Wave Advantage).
  - **KPI Scorecards & CSV Export**: Real-time metrics on kilometers walked, picker hours, inter-item separation, and downloadable WMS slotting plan.

---

## 🏃 Quick Start
Run the app using Streamlit:
```bash
streamlit run app.py
```
Or with explicit port:
```bash
streamlit run app.py --server.port 8501
```
Or Direct Link:
```bash
https://warehouse-slotting-qubo-n8aeefrlxytthij5beld7c.streamlit.app/
```
