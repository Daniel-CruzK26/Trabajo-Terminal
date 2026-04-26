import pandas as pd
from sklearn.cluster import DBSCAN

df = pd.read_csv('data/c101.csv')
X = df[df['CUST NO.'] != 0][['XCOORD.', 'YCOORD.']].values
dbscan = DBSCAN(eps=10, min_samples=3)
labels = dbscan.fit_predict(X)

print(f'Numero de clusters: {len(set(labels)) - (1 if -1 in labels else 0)}')
print(f'Labels: {set(labels)}')
