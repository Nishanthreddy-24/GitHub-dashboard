import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="GitHub Activity Dashboard",
page_icon = "",
layout = "wide"
)

st.title(" GitHub Activity Dashboard")
st.sidebar.title("GitHub Analytics")

username = st.text_input("Enter GitHub Username:")

if username:
    url = f"https://api.github.com/users/{username}/events"

    response = requests.get(url)
    if response.status_code != 200:
        st.error("user not found")
    else:
        data = response.json()

        if len(data) == 0:
            st.warning("No recent activity found")
        else:
            df = pd.DataFrame(data)

    df["repo"] = df["repo"].apply(lambda x: x["name"])
    df["date"] = pd.to_datetime(df["created_at"])
    df["event_type"] = df["type"]

    total_events = len(df)
    top_repo = df["repo"].value_counts().idxmax()
    top_event = df["event_type"].value_counts().idxmax()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Events", total_events)
    col2.metric("Top Repo", top_repo)
    col3.metric("Top Event", top_event)

    st.subheader("Event Distribution")
    event_counts = df["event_type"].value_counts()

    fig1 = px.bar(
        x=event_counts.index,
        y=event_counts.values,
        labels={"x": "Event_Type", "y": "Count"}
    )
    
    st.plotly_chart(fig1, use_container_width=True)
    st.subheader("Activity Timeline")

    daily = df.groupby(df["date"].dt.date).size()
    fig2 = px.line(
        x=daily.index,
        y=daily.values,
        labels={"x": "Date", "y": "Events"})
    
    st.plotly_chart(fig2, use_container_width=True)
    st.subheader("Top Repositories")

    repos = df["repo"].value_counts().head(5)
    fig3 = px.pie(
        values=repos.values,
        names=repos.index
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.subheader("Active Hours")

    df['hour'] = df["date"].dt.hour
    hours = df["hour"].value_counts().sort_index()
    fig4 = px.bar(
        x=hours.index,
        y=hours.values,
        labels={"x": "Hour", "y": "Events"}
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("ML Prediction")
    daily_df = daily.reset_index()
    daily_df.columns = ["date", "events"]

    daily_df["day_number"] = range(len(daily_df))
    x=daily_df[["day_number"]]
    y=daily_df[["events"]]
    model = LinearRegression()
    model.fit(x, y)
    next_day = [[len(daily_df)]]

    prediction = model.predict(next_day)
    prediction_events = round(prediction[0].item(), 2)

    st.success(f"Predicted next day activity : {prediction_events} events")

    future_x = list(daily_df["day_number"]) + [len(daily_df)]
    future_y = list(daily_df["events"]) + [prediction_events]
    fig5 = px.line(
        x=future_x,
        y=future_y,
        labels={"x": "Day", "y": "Events"},
        title="Future Activity Prediction"
    )
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Insights")
    st.write(f"Most common event: **{top_event}**")
    st.write(f"Most active repository: **{top_repo}**")
    st.write(f"Recent events analyzed: **{total_events}**")

    st.markdown("---")
    st.markdown("Bulit by Nishanth Reddy")

