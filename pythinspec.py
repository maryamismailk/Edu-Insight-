# import dataset
import pandas as pd
import re

# read dataset
dataset = pd.read_csv('data/reviews.csv')
print(dataset.head())
print(dataset.shape)

#i removed the third col cause of rebundancy
dataset= dataset.drop(dataset.columns[2], axis=1)
print(dataset.shape)
#check for null values
print(dataset.isnull().sum())
dataset = dataset.dropna(subset=["review", "label.2"]).copy()
#Cleaning the review text
dataset["review"] = dataset["review"].astype(str).str.strip()
#remove empty reviews
dataset = dataset[dataset["review"] != ""]

#convert to lower case
dataset['review'] = dataset['review'].str.lower()
#remove repeated characters
dataset['review'] = dataset['review'].apply(
    lambda x: re.sub(r'(.)\1{2,}', r'\1\1', x)
)
#remove html and url
dataset['review'] = dataset['review'].str.replace(r'<.*?>', '', regex=True)
dataset['review'] = dataset['review'].str.replace(r'http\S+|www.\S+', '', regex=True)
#remove punctuation
dataset['review'] = dataset['review'].apply(
    lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', x)
)
# remove extra spaces
dataset['review'] = dataset['review'].apply(
    lambda x: re.sub(r'\s+', ' ', x).strip()
)

#check for duplicates
print("Duplicate rows:", dataset.duplicated().sum())
print("Duplicate reviews:", dataset['review'].duplicated().sum())
#remove duplicates
dataset= dataset.drop_duplicates(subset='review', keep='first')

print("Rows after removing duplicates:", len(dataset))
print("Remaining duplicate reviews:", dataset['review'].duplicated().sum())

#cleaning the labels
dataset["label.2"] = dataset["label.2"].astype(str).str.strip().str.upper()


dataset["label.2"] = dataset["label.2"].replace({
    "TSRUE": "TRUE"
})
# check final dataset
print("Final dataset shape:", dataset.shape)
print("Missing values:")
print(dataset.isnull().sum())
print("Duplicate reviews:", dataset['review'].duplicated().sum())
print("Missing reviews:", dataset["review"].isnull().sum())
print(dataset.isnull().sum())

print(dataset.head())

# Final check before saving

print("Final missing values:")
print(dataset[["review", "label.2"]].isnull().sum())

print("Final dataset shape:", dataset.shape)

dataset.to_csv('data/cleaned2_reviews.csv', index=False)

#feha high class imbalance 90% true 10% fqlse
#making sure what is true and false means here till 3 stars its false and 4 stars and above its true
print(pd.crosstab(dataset["label"], dataset["label.2"]))