# importing required libraries
import pickle
import warnings

import numpy as np
import pandas as pd
from flask import Flask, render_template, request

from feature import FeatureExtraction

warnings.filterwarnings('ignore')

# Load the trained model
with open("pickle/model.pkl", "rb") as file:
    gbc = pickle.load(file)

# Initialize Flask app
app = Flask(__name__)
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        url = request.form["url"]
        obj = FeatureExtraction(url)
        features = obj.getFeaturesList()

        # Feature names expected by the model (include 'Index' first)
        feature_names = [
            'Index', 'UsingIP', 'LongURL', 'ShortURL', 'Symbol@', 'Redirecting//',
            'PrefixSuffix-', 'SubDomains', 'HTTPS', 'DomainRegLen', 'Favicon',
            'NonStdPort', 'HTTPSDomainURL', 'RequestURL', 'AnchorURL',
            'LinksInScriptTags', 'ServerFormHandler', 'InfoEmail', 'AbnormalURL',
            'WebsiteForwarding', 'StatusBarCust', 'DisableRightClick',
            'UsingPopupWindow', 'IframeRedirection', 'AgeofDomain', 'DNSRecording',
            'WebsiteTraffic', 'PageRank', 'GoogleIndex', 'LinksPointingToPage',
            'StatsReport'
        ]

        # Insert dummy Index (value 0) at the beginning of features
        x = pd.DataFrame([[0] + features], columns=feature_names)

        # Predict using CatBoost
        y_pred = gbc.predict(x)[0]
        y_pro_phishing = gbc.predict_proba(x)[0, 0]
        y_pro_non_phishing = gbc.predict_proba(x)[0, 1]

        pred = "It is {0:.2f}% safe to go".format(y_pro_phishing * 100)
        return render_template('index.html', xx=round(y_pro_non_phishing, 2), url=url, pred=pred)

    return render_template("index.html", xx=-1)


if __name__ == "__main__":
    app.run(debug=True)
