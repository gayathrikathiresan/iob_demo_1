import pandas as pd
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# Load data
accounts = pd.read_csv('processed_accounts.csv')
edges = pd.read_csv('processed_edges.csv')

# Build graph
G = nx.DiGraph()
for _, row in edges.iterrows():
    G.add_edge(row['src'], row['dst'], weight=row['amount'])

# Compute graph features
degree = dict(G.degree())
in_degree = dict(G.in_degree())
out_degree = dict(G.out_degree())
pagerank = nx.pagerank(G)

accounts['degree'] = accounts['node_id'].map(degree).fillna(0)
accounts['in_degree'] = accounts['node_id'].map(in_degree).fillna(0)
accounts['out_degree'] = accounts['node_id'].map(out_degree).fillna(0)
accounts['pagerank'] = accounts['node_id'].map(pagerank).fillna(0)

# Features
feature_cols = ['account_type_enc', 'branch_code_enc', 'out_count', 'out_sum', 'out_mean', 'out_type_mean', 'out_channel_mean', 'out_hour_mean', 'out_day_mean', 'out_month_mean', 'in_count', 'in_sum', 'in_mean', 'in_type_mean', 'in_channel_mean', 'in_hour_mean', 'in_day_mean', 'in_month_mean', 'degree', 'in_degree', 'out_degree', 'pagerank']

X = accounts[feature_cols]
y = accounts['label']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
prec = precision_score(y_test, pred, zero_division=0)
rec = recall_score(y_test, pred, zero_division=0)
f1 = f1_score(y_test, pred, zero_division=0)

print(f'Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}')

# Save model
joblib.dump(model, 'model.pkl')

# Save feature cols
joblib.dump(feature_cols, 'features.pkl')

# Save updated accounts
accounts.to_csv('processed_accounts.csv', index=False)