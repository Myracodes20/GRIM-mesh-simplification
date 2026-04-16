from train_importance_gnn import ModelNetImportanceDataset
d = ModelNetImportanceDataset('../data/processed/ModelNet40', categories=['chair'], max_per_category=2)
print(len(d))
print(d[0])