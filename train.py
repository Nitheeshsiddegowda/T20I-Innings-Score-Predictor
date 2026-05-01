import pandas as pd
import pickle
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# ---------------- LOAD DATA ----------------
df = pickle.load(open('dataset_level2.pkl','rb'))

# ---------------- CLEAN CITY ----------------
cities = np.where(
    df['city'].isnull(),
    df['venue'].str.split().apply(lambda x: x[0]),
    df['city']
)
df['city'] = cities
df.drop(columns=['venue'], inplace=True)

# ---------------- FILTER CITIES ----------------
eligible_cities = df['city'].value_counts()[df['city'].value_counts() > 600].index.tolist()
df = df[df['city'].isin(eligible_cities)]

# ---------------- FEATURE ENGINEERING ----------------

# current score
df['current_score'] = df.groupby(['match_id','batting_team'])['runs'].cumsum()

# overs and balls
df['over'] = df['ball'].apply(lambda x: int(str(x).split(".")[0]))
df['ball_no'] = df['ball'].apply(lambda x: int(str(x).split(".")[1]))

df['balls_bowled'] = (df['over'] * 6) + df['ball_no']

# balls left
df['balls_left'] = 120 - df['balls_bowled']
df['balls_left'] = df['balls_left'].apply(lambda x: 0 if x < 0 else x)

# wickets
df['player_dismissed'] = df.groupby(['match_id','batting_team'])['player_dismissed'].cumsum()
df['wickets_left'] = 10 - df['player_dismissed']

# current run rate
df['crr'] = df['current_score'] * 6 / (df['balls_bowled'] + 1)

# last 5 overs runs
groups = df.groupby('match_id')

match_ids = df['match_id'].unique()
last_five = []

for id in match_ids:
    last_five.extend(
        groups.get_group(id)['runs'].rolling(window=30, min_periods=1).sum().values.tolist()
    )

df['last_five'] = last_five

# ---------------- FINAL DATA ----------------

df = df[['batting_team','bowling_team','city',
         'current_score','balls_left','wickets_left',
         'crr','last_five']]

X = df.drop(columns=['current_score'])
y = df['current_score']

# ---------------- PIPELINE ----------------

trf = ColumnTransformer([
    ('trf', OneHotEncoder(sparse_output=False, drop='first'),
     ['batting_team','bowling_team','city'])
], remainder='passthrough')

pipe = Pipeline([
    ('step1', trf),
    ('step2', RandomForestRegressor())
])

# ---------------- TRAIN ----------------

pipe.fit(X, y)

# ---------------- SAVE MODEL ----------------

pickle.dump(pipe, open('pipe.pkl','wb'))

print("✅ Model trained and saved as pipe.pkl")