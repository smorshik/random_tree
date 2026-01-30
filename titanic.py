import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import plot_tree

df = pd.read_csv('titanic.csv', index_col=0, parse_dates=True)
df.head()



df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)

tree_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=12)

df['Title'] = df['Name'].apply(lambda name: name.split(',')[1].split('.')[0].strip())
replace_dict = {
    'Mlle': 'Miss',
    'Ms': 'Miss',
    'Mme': 'Mrs'
}
df['Title'] = df['Title'].replace(replace_dict)


if 'Rare' not in df['Title'].unique():
    rare_titles = ['Dr', 'Rev', 'Col', 'Major', 'Lady', 'Sir', 'Capt', 'Countess', 'Jonkheer', 'Don', 'the Countess']
    df['Title'] = df['Title'].replace(rare_titles, 'Rare')
dm = pd.get_dummies(df['Title'], dtype=int)
df_full = pd.concat([df, dm], axis=1)

df_full = df_full.drop(['Name', 'Title', 'Cabin', 'Ticket', 'Embarked'], axis=1)

print(df_full.info())

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Rare', 'Mrs', 'Mr', 'Miss', 'Master']

x = df_full[features]
y = df_full['Survived']

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

tree_model.fit(X_train, y_train)

accuracy = tree_model.score(X_test, y_test)

person = [3, 0, 35, 0, 0, 20, 0, 0, 1, 0, 0]

y_pred = tree_model.predict([person])
print(y_pred)

print("Train:", tree_model.score(X_train, y_train))
print("Test:", tree_model.score(X_test, y_test))
