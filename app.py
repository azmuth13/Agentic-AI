import streamlit as st
import requests
import json

# -----------------------------
# CONFIG
# -----------------------------
API_BASE = "http://127.0.0.1:8000"  # FastAPI backend URL

st.set_page_config(page_title="✈️ Trip Planner", page_icon="🌍", layout="centered")

st.title("🌍 AI Trip Planner")
st.caption("Powered by FastAPI + LangChain + Pinecone + Streamlit")

# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------
page = st.sidebar.radio(
    "Choose an action:",
    ["Flight Search", "Hotel Search", "Ask Travel Knowledge"]
)

# -----------------------------
# 1️⃣ FLIGHT SEARCH PAGE
# -----------------------------
if page == "Flight Search":
    st.header("✈️ Flight Search")
    with st.form("flight_form"):
        origin = st.text_input("Origin", placeholder="e.g., New York")
        destination = st.text_input("Destination", placeholder="e.g., Paris")
        date = st.date_input("Date")
        submitted = st.form_submit_button("Search Flights")

        if submitted:
            payload = {
                "origin": origin,
                "destination": destination,
                "date": str(date)
            }

            with st.spinner("Searching flights..."):
                try:
                    res = requests.post(f"{API_BASE}/flight-search", json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        st.success(f"Found {len(data['results'])} flights!")
                        st.json(data)
                    else:
                        st.error(f"❌ Failed: {res.text}")
                except Exception as e:
                    st.error(f"Error: {e}")

# -----------------------------
# 2️⃣ HOTEL SEARCH PAGE
# -----------------------------
elif page == "Hotel Search":
    st.header("🏨 Hotel Search")
    with st.form("hotel_form"):
        location = st.text_input("Location", placeholder="e.g., Tokyo")
        checkin = st.date_input("Check-in Date")
        checkout = st.date_input("Check-out Date")
        submitted = st.form_submit_button("Search Hotels")

        if submitted:
            payload = {
                "location": location,
                "checkin": str(checkin),
                "checkout": str(checkout)
            }

            with st.spinner("Searching hotels..."):
                try:
                    res = requests.post(f"{API_BASE}/hotel-search", json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        st.success("✅ Hotel results received!")
                        st.json(data)
                    else:
                        st.error(f"❌ Failed: {res.text}")
                except Exception as e:
                    st.error(f"Error: {e}")

# -----------------------------
# 3️⃣ TRAVEL KNOWLEDGE (RAG)
# -----------------------------
elif page == "Ask Travel Knowledge":
    st.header("🧠 Ask the Travel Knowledge Base")
    question = st.text_area("Ask a travel-related question:", placeholder="e.g., What are Emirates baggage rules?")
    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question first.")
        else:
            payload = {"question": question}
            with st.spinner("Thinking..."):
                try:
                    res = requests.post(f"{API_BASE}/travel-knowledge", json=payload)
                    if res.status_code == 200:
                        data = res.json()
                        st.success("✅ Answer retrieved!")
                        st.markdown(f"**Answer:** {data['answer']}")
                        if data.get("sources"):
                            st.markdown("**Sources:**")
                            for src in data["sources"]:
                                st.write("-", src.get("source"))
                    else:
                        st.error(f"❌ Failed: {res.text}")
                except Exception as e:
                    st.error(f"Error: {e}")
