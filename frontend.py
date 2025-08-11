import streamlit as st
import requests

# --- Constants ---
BACKEND_URL = "http://localhost:1234/generate-news-audio"
MAX_TOPICS = 3

# --- Helper Functions ---
def format_source_option(option: str) -> str:
    """Provides a nicely formatted string with an icon for the selectbox."""
    icons = {"news": "🌐", "reddit": "🤖", "both": "🤝"}
    return f"{icons.get(option, ' ')} {option.capitalize()}"

def handle_api_error(response):
    """Displays a user-friendly error message from the API response."""
    try:
        error_detail = response.json().get("detail", "Unknown error from API.")
        st.error(f"API Error ({response.status_code}): {error_detail}")
    except ValueError:
        st.error(f"Error: Received an invalid response from the server. Status code: {response.status_code}")

# --- Main Application UI ---
def main():
    st.set_page_config(page_title="NewsNinja", page_icon="🥷", layout="centered")
    st.title("🥷 NewsNinja")
    st.markdown("#### 🎙️ Your News & Reddit Audio Summarizer")

    # --- Session State Initialization ---
    if 'topics' not in st.session_state:
        st.session_state.topics = []
    if 'input_key' not in st.session_state:
        st.session_state.input_key = 0

    # --- Sidebar for Settings ---
    with st.sidebar:
        st.header("⚙️ Settings")
        source_type = st.selectbox(
            "Select Data Source(s)",
            options=["both", "news", "reddit"],
            format_func=format_source_option,
            help="Choose whether to get summaries from news, Reddit, or both."
        )

    # --- Topic Management ---
    st.markdown("##### 1. Add Topics to Analyze")
    col1, col2 = st.columns([3, 1])
    with col1:
        new_topic = st.text_input(
            "Enter a topic",
            key=f"topic_input_{st.session_state.input_key}",
            placeholder="e.g., 'Quantum Computing' or 'Climate Change'"
        )
    with col2:
        # Disable button if max topics reached or input is empty
        add_disabled = len(st.session_state.topics) >= MAX_TOPICS or not new_topic.strip()
        if st.button("Add Topic ➕", disabled=add_disabled, use_container_width=True):
            st.session_state.topics.append(new_topic.strip())
            st.session_state.input_key += 1 # Reset input field
            st.rerun()

    # --- Display Selected Topics ---
    if st.session_state.topics:
        st.markdown("---")
        st.subheader("✅ Selected Topics")
        for i, topic in enumerate(st.session_state.topics):
            cols = st.columns([4, 1])
            cols[0].info(f"**{i+1}.** {topic}")
            if cols[1].button("Remove ❌", key=f"remove_{i}", use_container_width=True):
                del st.session_state.topics[i]
                st.rerun()

    # --- Analysis and Audio Generation ---
    st.markdown("---")
    st.markdown("##### 2. Generate Your Audio Summary")
    if st.button("🚀 Generate Audio", disabled=not st.session_state.topics, type="primary", use_container_width=True):
        with st.spinner("Analyzing sources and generating audio... This may take a moment."):
            try:
                # API Request
                response = requests.post(
                    BACKEND_URL,
                    json={
                        "topics": st.session_state.topics,
                        "source_type": source_type
                    },
                    timeout=300 # 5 minute timeout for long-running scrapes
                )

                # Handle Response
                if response.status_code == 200:
                    st.success("🎉 Audio summary generated successfully!")
                    st.audio(response.content, format="audio/mpeg")
                    st.download_button(
                        "Download Audio",
                        data=response.content,
                        file_name="newsninja_summary.mp3",
                        mime="audio/mpeg",
                        use_container_width=True
                    )
                else:
                    handle_api_error(response)

            except requests.exceptions.ConnectionError:
                st.error("🔌 Connection Error: Could not connect to the backend. Is it running?")
            except requests.exceptions.RequestException as e:
                st.error(f"A request error occurred: {e}")


if __name__ == "__main__":
    main()
