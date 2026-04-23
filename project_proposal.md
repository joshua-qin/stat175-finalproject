Graph-Based Bond Spread Prediction with Conformal Inference

Bond pricing is inherently relational, since a bond's fair value depends not just on its own features, but also on its relationships to other securities sharing issuers, sectors, maturities, and underlying equities. We propose building a graph neural network (GNN) on an underlying graph, where nodes represent bonds and edges encode these multi-relational similarities (e.g. we set up a complete graph where edge weights indicate bond similarities), trained to predict each bond's spread residual relative to a benchmark method. Unlike equities, bonds introduce rich structure through interest rate sensitivity and maturity, making the graph topology especially meaningful and non-trivial.

The core contribution of this project is applying conformal prediction to produce rigorous, prediction intervals on top of one-shot GNN outputs. Rather than predicting a single spread estimate, we output intervals that contain the true spread with a user-specified probability, analogous to a price range rather than a point estimate. This is practically valuable for fixed income trading strategies, where traders care not just about a model's best guess but about the uncertainty around it. We will investigate how conformal inference interacts with graph structure, such as whether nodes that are more central or better-connected yield tighter intervals, and how coverage guarantees hold under the non-i.i.d. dependence structure inherent to graph data. We will compare GNN-based conformal intervals against tabular baselines (linear regression, XGBoost) to assess whether relational structure meaningfully improves both point predictions and interval efficiency.

Data: 
FINRA TRACE bond trade data
SEC EDGAR bond metadata
US Treasury yield curves
FRED macro indicators
Public equity prices for underlying issuers.

Reference papers:
Uncertainty Quantification over Graph with Conformalized Graph Neural Networks
Conformal Prediction Sets for Graph Neural Networks
