import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from data_loader import load_world_cup_shots

# Features shared by training, evaluation and the SHAP explainer
FEATURES = ['distance_to_goal', 'angle_to_goal', 'is_header', 'is_penalty']

# StatsBomb pitch: 120 x 80 units (StatsBomb documents these as yards).
# The goal sits on x = 120, centred on y = 40, posts 8 yards apart.
GOAL_X, GOAL_Y, GOAL_WIDTH = 120.0, 40.0, 8.0


def _name_is(value, target):
    """StatsBomb fields arrive either as a plain string or as {'name': ...}."""
    if isinstance(value, dict):
        value = value.get('name')
    return 1 if value == target else 0


def engineer_xg_features(raw_df):
    print("Calculating Shot Geometry...")
    # Prevent in-place mutation warnings
    df = raw_df.copy()

    dx = GOAL_X - df['x']
    dy = (GOAL_Y - df['y']).abs()

    # Straight-line distance to the centre of the goal, in StatsBomb units (yards)
    df['distance_to_goal'] = np.sqrt(dx**2 + dy**2)

    # True shot angle: the angle (radians) between the lines from the shot to
    # each post, i.e. how much of the goal mouth the shooter can see. Wide
    # shots and shots from tight angles get small values. arctan2 keeps the
    # angle in (0, pi) even for shots taken from almost on the goal line.
    half = GOAL_WIDTH / 2
    df['angle_to_goal'] = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - half**2)

    df['is_header'] = df['shot_body_part'].apply(lambda v: _name_is(v, 'Head'))

    # In-game penalties are fixed 12-yard central shots with a far higher
    # conversion rate than open play from the same spot; without this flag
    # the geometry features can't tell them apart.
    if 'shot_type' in df.columns:
        df['is_penalty'] = df['shot_type'].apply(lambda v: _name_is(v, 'Penalty'))
    else:
        df['is_penalty'] = 0

    return df.dropna(subset=['distance_to_goal', 'angle_to_goal'])

def train_and_predict_all():
    """
    Full pipeline called by Streamlit's @st.cache_data.
    Loads data, engineers features, trains with honest eval,
    and returns the enriched DataFrame with xg_model predictions.
    """
    raw_df = load_world_cup_shots()
    df = engineer_xg_features(raw_df)

    X = df[FEATURES]
    y = df['is_goal']

    # Stratify ensures exact goal ratio in both splits for reproducible AUC
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(eval_metric='logloss', random_state=42)
    model.fit(X_train, y_train)

    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"🧠 xG Model Validation AUC Score: {auc:.3f}")
    if 'shot_statsbomb_xg' in df.columns:
        # Benchmark: StatsBomb's own xG on the same held-out shots
        sb_auc = roc_auc_score(y_test, df.loc[X_test.index, 'shot_statsbomb_xg'])
        print(f"   StatsBomb's own xG on the same test shots: {sb_auc:.3f}")

    # Predict xG for ALL shots so the dashboard has per-player totals
    df['xg_model'] = model.predict_proba(X)[:, 1]
    return df

if __name__ == "__main__":
    train_and_predict_all()