import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, QuantileTransformer, OrdinalEncoder

# Find categorical columns from respective text files
# Repeating column headers with numbers were generated with https://www.mynikko.com/tools/tool_incrementstr.html

def process_ieee(csv_dir, join_col, val_split=15, test_split=20, y_as_feature=False, preprocessing=False, save_to_csv=True):
    identity_df = pd.read_csv(csv_dir / "train_identity.csv")
    transac_df = pd.read_csv(csv_dir / "train_transaction.csv")
    # print class rates in both dataframes
    print("Class distribution in train_transaction.csv:\n", transac_df['isFraud'].value_counts(normalize=True))
    print("Total samples:", len(transac_df))

    merged_df = pd.merge(identity_df, transac_df, on=join_col)
    # merged_df = transac_df

    # drop columns with > 20% missing values
    merged_df = merged_df.dropna(thresh=len(merged_df) * 0.8, axis=1)
    # print("Merged data with dropped features:", merged_df.shape)  

    with open(csv_dir / "cat_identity.txt", "r") as f:
        cat_identity = [line.strip() for line in f]
    with open(csv_dir / "cat_transaction.txt", "r") as f:
        cat_transaction = [line.strip() for line in f]     
    cat_headers = list(set(cat_identity + cat_transaction))
    cat_cols = list(merged_df.columns.intersection(cat_headers))
    num_cols = [c for c in merged_df.columns if c not in cat_cols and c not in [join_col, 'isFraud']]

    # drop categorical features with too many unique labels/categories
    large_cat_features = [col for col in cat_cols if merged_df[col].nunique(dropna=False) > 80]
    merged_df = merged_df.drop(columns=large_cat_features)
    cat_cols = list(merged_df.columns.intersection(cat_headers))

    # drop non-feature join column (transaction_id)
    if join_col in merged_df.columns:
        merged_df = merged_df.drop(columns=[join_col])

    # imputation with median for numerical features and mode for categorical features
    for col in cat_cols:
        mode_val = merged_df[col].mode()[0]
        merged_df[col] = merged_df[col].fillna(mode_val).astype(str)
    for col in num_cols:
        median_val = merged_df[col].median()
        merged_df[col] = merged_df[col].fillna(median_val)

    # y_class = merged_df['isFraud'].values.astype(np.int64)
    # add labels column as the final column in categorical features
    if y_as_feature:
        merged_df['isFraud'] = merged_df.pop('isFraud')
        cat_cols.append('isFraud')

    if save_to_csv:
        merged_df.to_csv(csv_dir / "ieee_train.csv", index=False)

    print("Class distribution in updated dataset", merged_df['isFraud'].value_counts(normalize=True))
    test_frac = test_split / 100.0
    val_frac = val_split / (100.0 - test_split) 
    train_df, test_df = train_test_split(
        merged_df, test_size=test_frac, stratify=merged_df['isFraud'], random_state=42, shuffle=True
    )
    train_df, val_df = train_test_split(
        train_df, test_size=val_frac, stratify=train_df['isFraud'], random_state=42, shuffle=True
    )

    if preprocessing:
        num_scaler = QuantileTransformer(output_distribution='normal', random_state=42, n_quantiles=2000)
        num_scaler.fit(train_df[num_cols].values)
        cat_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        cat_encoder.fit(train_df[cat_cols].values)

    splits = {'train': train_df, 'val': val_df, 'test': test_df}
    for split_name, df in splits.items():
        y = df['isFraud'].values.astype(np.int64)
        if preprocessing:
            X_num = num_scaler.transform(df[num_cols].values).astype(np.float32)
            X_cat = cat_encoder.transform(df[cat_cols].values).astype(np.int64)
        else:
            X_num = df[num_cols].values.astype(float)
            X_cat = df[cat_cols].values.astype(str)
        # X_cat = X_cat.astype(np.int64)

        # if split_name == 'train':
        #     for i in range(X_cat.shape[1]):
        #         vals = np.unique(X_cat[:, i])
        #         print(i, vals[:20], len(vals))
        # values, counts = np.unique(X_cat[:, 2], return_counts=True)

        # save output matrices as numpy files
        np.save(csv_dir / f'X_num_{split_name}.npy', X_num)
        np.save(csv_dir / f'X_cat_{split_name}.npy', X_cat)
        np.save(csv_dir / f'y_{split_name}.npy', y)

        print(f"[{split_name.upper()}] - saved X_num: {X_num.shape}, X_cat: {X_cat.shape}, y: {y.shape}")            

def main():
    # credit card dataset was split into 65/15/20 for train/val/test
    # parser = argparse.ArgumentParser()
    ieee_dir = Path("data/ieee")
    join_col = "TransactionID"
    val_split = 15
    test_split = 20
    process_ieee(ieee_dir, join_col, val_split=val_split, test_split=test_split, y_as_feature=False, preprocessing=False, save_to_csv=True)

if __name__ == '__main__':
    main()