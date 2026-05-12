import pandas as pd
from sklearn.preprocessing import LabelEncoder

accounts = pd.read_csv('accounts.csv')
legit = pd.read_csv('legitimate_transactions.csv')
illegit = pd.read_csv('illegitimate_transactions.csv')
transactions = pd.concat([legit, illegit], ignore_index=True)

# Labels: accounts that are senders in illegitimate transactions are mules
mule_accounts = set(illegit['sender_account_id'])
accounts['label'] = accounts['account_id'].isin(mule_accounts).astype(int)

# Encode account features
le_acc_type = LabelEncoder()
le_branch = LabelEncoder()
accounts['account_type_enc'] = le_acc_type.fit_transform(accounts['account_type'])
accounts['branch_code_enc'] = le_branch.fit_transform(accounts['branch_code'])

# Edges
edges = transactions[['sender_account_id', 'receiver_account_id', 'amount', 'transaction_type', 'channel', 'timestamp', 'is_suspicious']].copy()

# Encode edge features
le_type = LabelEncoder()
le_channel = LabelEncoder()
edges['transaction_type_enc'] = le_type.fit_transform(edges['transaction_type'])
edges['channel_enc'] = le_channel.fit_transform(edges['channel'])

# Timestamp features
edges['timestamp'] = pd.to_datetime(edges['timestamp'])
edges['hour'] = edges['timestamp'].dt.hour
edges['day'] = edges['timestamp'].dt.day
edges['month'] = edges['timestamp'].dt.month

# Node map
node_map = {aid: i for i, aid in enumerate(accounts['account_id'])}
accounts['node_id'] = accounts['account_id'].map(node_map)

# Map edges to node ids
edges['src'] = edges['sender_account_id'].map(node_map)
edges['dst'] = edges['receiver_account_id'].map(node_map)

# Drop rows with NaN (if any account not in accounts, but assume all are)
edges = edges.dropna()

# Aggregate edge features to nodes
out_agg = edges.groupby('src').agg({
    'amount': ['count', 'sum', 'mean'],
    'transaction_type_enc': ['mean'],
    'channel_enc': ['mean'],
    'hour': ['mean'],
    'day': ['mean'],
    'month': ['mean']
}).fillna(0)
out_agg.columns = ['_'.join(col).strip() for col in out_agg.columns.values]

accounts = accounts.merge(out_agg, left_on='node_id', right_index=True, how='left').fillna(0)

accounts.rename(columns={
    'amount_count': 'out_count',
    'amount_sum': 'out_sum',
    'amount_mean': 'out_mean',
    'transaction_type_enc_mean': 'out_type_mean',
    'channel_enc_mean': 'out_channel_mean',
    'hour_mean': 'out_hour_mean',
    'day_mean': 'out_day_mean',
    'month_mean': 'out_month_mean'
}, inplace=True)

in_agg = edges.groupby('dst').agg({
    'amount': ['count', 'sum', 'mean'],
    'transaction_type_enc': ['mean'],
    'channel_enc': ['mean'],
    'hour': ['mean'],
    'day': ['mean'],
    'month': ['mean']
}).fillna(0)
in_agg.columns = ['_'.join(col).strip() for col in in_agg.columns.values]

accounts = accounts.merge(in_agg, left_on='node_id', right_index=True, how='left').fillna(0)

accounts.rename(columns={
    'amount_count': 'in_count',
    'amount_sum': 'in_sum',
    'amount_mean': 'in_mean',
    'transaction_type_enc_mean': 'in_type_mean',
    'channel_enc_mean': 'in_channel_mean',
    'hour_mean': 'in_hour_mean',
    'day_mean': 'in_day_mean',
    'month_mean': 'in_month_mean'
}, inplace=True)

# Save
accounts.to_csv('processed_accounts.csv', index=False)
edges.to_csv('processed_edges.csv', index=False)