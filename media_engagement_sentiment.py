
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")                      # remove this line to open charts in a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. Sentiment lexicon
# ----------------------------------------------------------------------------
POSITIVE = {"love", "great", "amazing", "awesome", "good", "excellent", "happy", "best", "fantastic",
            "wonderful", "brilliant", "enjoy", "enjoyed", "perfect", "beautiful", "win", "inspiring",
            "helpful", "fun", "impressive", "superb", "recommend", "thrilled", "proud"}
NEGATIVE = {"hate", "terrible", "awful", "bad", "worst", "poor", "sad", "angry", "boring", "disappointing",
            "disappointed", "horrible", "fail", "failed", "useless", "annoying", "waste", "broken",
            "slow", "rude", "scam", "disgusting", "regret", "overpriced"}
NEGATORS = {"not", "no", "never", "dont", "don't", "isn't", "wasn't", "cant", "can't", "hardly"}
BOOSTERS = {"very", "really", "extremely", "so", "super", "absolutely"}
STOPWORDS = {"the", "a", "an", "is", "are", "was", "it", "this", "that", "and", "to", "of", "in", "on", "for",
             "i", "we", "you", "my", "our", "with", "at", "just", "so", "be", "its", "very", "really"}


def tokenize(text):
    return re.findall(r"[a-z']+", str(text).lower())


def sentiment_score(text):
    """Return a score between -1 (very negative) and +1 (very positive)."""
    words = tokenize(text)
    score = 0.0
    for i, w in enumerate(words):
        value = 1.0 if w in POSITIVE else -1.0 if w in NEGATIVE else 0.0
        if value == 0.0:
            continue
        if i > 0 and words[i - 1] in BOOSTERS:
            value *= 1.5
        if any(p in NEGATORS for p in words[max(0, i - 2):i]):
            value *= -1                       # "not good" becomes negative
        score += value
    return float(np.clip(score / 3, -1, 1))   # scale so 3 strong words reach the limit


def label(score):
    return "Positive" if score >= 0.15 else "Negative" if score <= -0.15 else "Neutral"


# ----------------------------------------------------------------------------
# 2. Data: load posts.csv or create a sample dataset
# ----------------------------------------------------------------------------
def make_sample(n=400, seed=7):
    rng = np.random.default_rng(seed)
    pos = ["I love this new feature, it is amazing", "Great event today, really enjoyed it",
           "Best update ever, so helpful and fun", "Absolutely fantastic service, highly recommend",
           "Proud of the team, wonderful work", "This is excellent and very inspiring"]
    neg = ["Terrible experience, very disappointing", "I hate the new design, it is awful",
           "Worst update ever, slow and broken", "Not good at all, total waste of money",
           "Rude support and overpriced plans", "Boring content, I regret watching"]
    neu = ["New post goes live on Friday", "Check the schedule for next week",
           "Team meeting notes are shared", "Details about the launch event",
           "Update on opening hours", "Sharing the weekly report"]
    platforms = {"Instagram": 1.3, "Facebook": 1.0, "Twitter": 0.8, "YouTube": 1.5, "LinkedIn": 0.7}
    start = pd.Timestamp("2026-09-01")
    rows = []
    for i in range(n):
        kind = rng.choice(["pos", "neg", "neu"], p=[0.45, 0.25, 0.30])
        text = rng.choice(pos if kind == "pos" else neg if kind == "neg" else neu)
        platform = rng.choice(list(platforms))
        views = int(rng.integers(500, 20000) * platforms[platform])
        boost = {"pos": 1.35, "neg": 1.1, "neu": 0.7}[kind]      # emotional posts get more reactions
        rate = rng.uniform(0.02, 0.09) * boost
        total = int(views * rate)
        likes = int(total * 0.7)
        comments = int(total * 0.18)
        shares = total - likes - comments
        date = start + pd.Timedelta(days=int(rng.integers(0, 60)), hours=int(rng.integers(6, 23)))
        rows.append([i + 1, date, platform, text, likes, shares, comments, views])
    return pd.DataFrame(rows, columns=["post_id", "date", "platform", "text", "likes", "shares", "comments", "views"])


if os.path.exists("posts.csv"):
    df = pd.read_csv("posts.csv", parse_dates=["date"])
    print("Loaded posts.csv")
else:
    df = make_sample()
    df.to_csv("posts.csv", index=False)
    print("posts.csv not found, created a sample dataset")

df = df.dropna(subset=["text", "views"]).copy()
print(f"{len(df)} posts from {df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}\n")

# ----------------------------------------------------------------------------
# 3. Engagement and sentiment columns
# ----------------------------------------------------------------------------
df["engagements"] = df["likes"] + df["shares"] + df["comments"]
df["engagement_rate"] = df["engagements"] / df["views"] * 100          # percent of viewers who reacted
df["sentiment_score"] = df["text"].apply(sentiment_score)
df["sentiment"] = df["sentiment_score"].apply(label)
df["hour"] = df["date"].dt.hour
df["weekday"] = df["date"].dt.day_name()

# ----------------------------------------------------------------------------
# 4. Analysis
# ----------------------------------------------------------------------------
print("=== Engagement by platform ===")
by_platform = df.groupby("platform").agg(posts=("post_id", "count"), avg_views=("views", "mean"),
                                         avg_engagement_rate=("engagement_rate", "mean"),
                                         avg_sentiment=("sentiment_score", "mean")).round(2)
print(by_platform.sort_values("avg_engagement_rate", ascending=False), "\n")

print("=== Sentiment distribution ===")
dist = df["sentiment"].value_counts()
print((dist / len(df) * 100).round(1).astype(str) + " %", "\n")

print("=== Engagement by sentiment ===")
by_sent = df.groupby("sentiment")[["likes", "shares", "comments", "engagement_rate"]].mean().round(2)
print(by_sent, "\n")

corr = df["sentiment_score"].corr(df["engagement_rate"])
print(f"Correlation between sentiment score and engagement rate: {corr:.2f}\n")

print("=== Best posting times ===")
best_hour = df.groupby("hour")["engagement_rate"].mean().idxmax()
best_day = df.groupby("weekday")["engagement_rate"].mean().idxmax()
print(f"Best hour: {best_hour}:00    Best weekday: {best_day}\n")

print("=== Top words in positive and negative posts ===")
for s in ("Positive", "Negative"):
    words = [w for t in df.loc[df["sentiment"] == s, "text"] for w in tokenize(t) if w not in STOPWORDS]
    print(s, ":", Counter(words).most_common(6))

print("\n=== Top 5 posts by engagement rate ===")
print(df.nlargest(5, "engagement_rate")[["platform", "sentiment", "engagement_rate", "text"]].round(2).to_string(index=False))

# ----------------------------------------------------------------------------
# 5. Charts
# ----------------------------------------------------------------------------
colors = {"Positive": "#2e9e6b", "Neutral": "#8a8fa3", "Negative": "#d64550"}
fig, ax = plt.subplots(2, 2, figsize=(12, 8))

by_platform["avg_engagement_rate"].sort_values().plot.barh(ax=ax[0, 0], color="#4f6bed")
ax[0, 0].set_title("Average engagement rate by platform (%)")

ax[0, 1].pie(dist, labels=dist.index, autopct="%1.1f%%", startangle=90, colors=[colors[k] for k in dist.index])
ax[0, 1].set_title("Sentiment distribution")

order = [s for s in ("Positive", "Neutral", "Negative") if s in by_sent.index]
ax[1, 0].bar(order, by_sent.loc[order, "engagement_rate"], color=[colors[k] for k in order])
ax[1, 0].set_title("Average engagement rate by sentiment (%)")

weekly = df.set_index("date").resample("W")[["engagement_rate", "sentiment_score"]].mean()
ax[1, 1].plot(weekly.index, weekly["engagement_rate"], marker="o", color="#4f6bed", label="Engagement rate (%)")
ax[1, 1].set_ylabel("Engagement rate (%)")
twin = ax[1, 1].twinx()
twin.plot(weekly.index, weekly["sentiment_score"], marker="s", color="#d98324", label="Sentiment score")
twin.set_ylabel("Sentiment score")
ax[1, 1].set_title("Weekly trend")
ax[1, 1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("analysis.png", dpi=130)
df.to_csv("posts_analyzed.csv", index=False)
print("\nSaved: analysis.png and posts_analyzed.csv")
