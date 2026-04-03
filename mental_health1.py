import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from mlxtend.classifier import StackingClassifier
from sklearn.model_selection import train_test_split
import warnings
import pickle

warnings.filterwarnings("ignore")

# Load dataset
data = pd.read_csv("mental_health.csv")

# Gender normalization
male_str = ["male", "m", "male-ish", "maile", "mal", "male (cis)", "make", "male ", "man", "msle", "mail", "malr", "cis man", "Cis Male", "cis male"]
trans_str = ["trans-female", "something kinda male?", "queer/she/they", "non-binary", "nah", "all", "enby", "fluid", "genderqueer", "androgyne", "agender",
             "male leaning androgynous", "guy (-ish) ^_^", "trans woman", "neuter", "female (trans)", "queer", "ostensibly male, unsure what that really means"]
female_str = ["cis female", "f", "female", "woman", "femake", "female ", "cis-female/femme", "female (cis)", "femail"]

# Normalize Gender
for index, row in data.iterrows():
    gender = str(row['Gender']).lower()
    if gender in male_str:
        data.at[index, 'Gender'] = 'male'
    elif gender in female_str:
        data.at[index, 'Gender'] = 'female'
    elif gender in trans_str:
        data.at[index, 'Gender'] = 'trans'

# Remove invalid gender values
stk_list = ['A little about you', 'p']
data = data[~data['Gender'].isin(stk_list)]

# Convert categorical columns to numerical
data['Gender'] = data['Gender']
