import streamlit as st
from google.cloud import bigquery
import vertexai
from vertexai.generative_models import GenerativeModel
import os
import json
from google.cloud import translate_v2 as translate
from google.cloud import texttospeech
import pandas as pd
from datetime import datetime
import time

# ======================== Page Configuration ========================
st.set_page_config(
    page_title="Resilience AI | GDG VTU",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a modern, sleek appearance
st.markdown("""
<style>
    /* Gradient text for main header */
    .main-header {
        font-size: 3rem;
        background: -webkit-linear-gradient(#1E88E5, #00ACC1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0px;
        padding-bottom: 10px;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    /* Enhance metric values */
    [data-testid="stMetricValue"] {
        color: #1E88E5;
        font-weight: 700;
    }
    /* Style download buttons to be prominent */
    .stDownloadButton > button {
        border-radius: 8px;
        border: 1px solid #1E88E5;
        color: #1E88E5;
    }
    .stDownloadButton > button:hover {
        background-color: #1E88E5;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ======================== Load Agent Personas ========================
@st.cache_resource
def load_agents():
    """Load agent personas from JSON file."""
    try:
        with open('agents.json', 'r') as f:
            agents = json.load(f)
        return agents
    except FileNotFoundError:
        st.error("❌ `agents.json` not found. Please place the file in the app directory.")
        st.stop()
    except json.JSONDecodeError:
        st.error("❌ `agents.json` is not valid JSON.")
        st.stop()

agents = load_agents()

# ======================== Main Area Branding ========================
# Fixed image loading with explicit path checking
image_path = "header.png"
if os.path.exists(image_path):
    st.image(image_path, use_container_width=True)
else:
    st.warning(f"⚠️ Header image not found at `{image_path}`. Please ensure the file is uploaded to the correct directory.")

st.markdown('<p class="main-header">Resilience AI: Belagavi Water Security</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Multi-agent AI system for drought prediction and municipal advisory</p>', unsafe_allow_html=True)

# ======================== Sidebar Configuration ========================
with st.sidebar:
    st.title("⚙️ Configuration")
    
    # Model selection (Using guaranteed available models for Trial Billing)
    model_name = st.selectbox(
        "Gemini Model",
        [
            "gemini-3.0-flash",
            "gemini-3.0-pro",
            "gemini-2.5-flash", 
            "gemini-2.0-flash",
            "gemini-1.5-flash"
        ],
        index=0,
        help="App will auto-fallback to stable versions if Trial Billing restricts access."
    )
    # TTS voice selection
    tts_voice = st.selectbox(
        "TTS Voice (Kannada)",
        ["kn-IN-Standard-A", "kn-IN-Standard-B"],
        index=0,
        help="Select the Text-to-Speech voice for Kannada broadcasts."
    )
    
    # Forecast horizon slider
    days = st.slider(
        "Forecast Horizon (Days):",
        min_value=7,
        max_value=60,
        value=30,
        help="How many days ahead to forecast water levels?"
    )
    
    # Project info
    st.divider()
    st.markdown("### 📍 Project Info")
    st.caption("Built at **GDG on Campus, VTU Belagavi**")
    st.caption("Water security forecasting using BigQuery ML + Gemini agents")
    
    # Refresh button
    st.divider()
    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.clear()
        st.rerun()

# ======================== BigQuery Forecast (Cached) ========================
@st.cache_data(ttl=3600)  # cache for 1 hour
def run_bigquery_forecast(project_id, days):
    """Run BigQuery ML forecast and return DataFrame."""
    try:
        client = bigquery.Client(project=project_id)
        query = f"""
        SELECT DATE(forecast_timestamp) as date, forecast_value
        FROM ML.FORECAST(MODEL `vtu_workspace.water_forecast_model`, STRUCT({days} AS horizon))
        ORDER BY date ASC
        """
        df = client.query(query).to_dataframe()
        if df.empty:
            st.warning("⚠️ No forecast data returned. Please check the model and data.")
            return None
        return df
    except Exception as e:
        st.error(f"❌ BigQuery error: {str(e)}")
        return None

# ======================== Agent Helpers ========================
def run_agent(agent_key, prompt, model):
    """Run a single agent and return the generated text."""
    try:
        response = model.generate_content(
            prompt,
            generation_config={"temperature": agents[agent_key]["temperature"]}
        )
        return response.text
    except Exception as e:
        st.error(f"❌ Agent {agent_key} failed: {str(e)}")
        return None

def translate_text(text, target_lang="kn"):
    """Translate text to Kannada."""
    try:
        translate_client = translate.Client()
        result = translate_client.translate(text, target_language=target_lang)
        return result["translatedText"]
    except Exception as e:
        st.error(f"❌ Translation failed: {str(e)}")
        return None

def text_to_speech(text, language_code="kn-IN", voice_name="kn-IN-Standard-A"):
    """Convert text to speech, handling Google's 5000-byte limit by chunking."""
    try:
        client = texttospeech.TextToSpeechClient()
        voice = texttospeech.VoiceSelectionParams(
            language_code=language_code,
            name=voice_name
        )
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )

        chunk_size = 1000 
        text_chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        
        combined_audio = b""
        
        for chunk in text_chunks:
            synthesis_input = texttospeech.SynthesisInput(text=chunk)
            response = client.synthesize_speech(
                input=synthesis_input, voice=voice, audio_config=audio_config
            )
            combined_audio += response.audio_content
            
        return combined_audio
    except Exception as e:
        st.error(f"❌ TTS failed: {str(e)}")
        return None

# ======================== Main Execution ========================
# Initialize session state keys
if "forecast_df" not in st.session_state:
    st.session_state.forecast_df = None
if "analyst_report" not in st.session_state:
    st.session_state.analyst_report = None
if "policy_protocol" not in st.session_state:
    st.session_state.policy_protocol = None
if "public_advisory" not in st.session_state:
    st.session_state.public_advisory = None
if "kannada_text" not in st.session_state:
    st.session_state.kannada_text = None
if "audio_content" not in st.session_state:
    st.session_state.audio_content = None

# Center the button using columns
_, center_col, _ = st.columns([1, 2, 1])

with center_col:
    run_btn = st.button("🚀 Initialize Multi-Agent Brain Trust", type="primary", use_container_width=True)

if run_btn:
    # Reset previous outputs
    for key in ["forecast_df", "analyst_report", "policy_protocol", "public_advisory", "kannada_text", "audio_content"]:
        st.session_state[key] = None
    
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project_id:
        st.error("❌ GOOGLE_CLOUD_PROJECT environment variable not set.")
        st.stop()
    
    try:
        vertexai.init(project=project_id, location="us-central1")
    except Exception as e:
        st.error(f"❌ Vertex AI initialization failed: {str(e)}")
        st.stop()
    
    model = GenerativeModel(model_name)
    
    with st.status("🤖 Initializing multi-agent brain trust...", expanded=True) as status:
        # Step 1: BigQuery Forecast
        status.update(label="📊 Querying BigQuery ML Forecast...", state="running")
        st.session_state.forecast_df = run_bigquery_forecast(project_id, days)
        if st.session_state.forecast_df is None:
            status.update(label="❌ Forecast failed", state="error")
            st.stop()
        
        df = st.session_state.forecast_df
        min_val = df["forecast_value"].min()
        max_val = df["forecast_value"].max()
        trend = "increasing" if df["forecast_value"].iloc[-1] > df["forecast_value"].iloc[0] else "decreasing"
        st.write(f"✅ Forecast ready: {len(df)} days, trend {trend}, range {min_val:.1f}–{max_val:.1f}")
        
        # Step 2: Analyst Agent
        status.update(label="🧠 Agent 1 (Analyst) is reviewing the data...", state="running")
        data_summary = df.describe().to_string()
        prompt_analyst = f"System: {agents['analyst']['role']}\nTask: {agents['analyst']['task']}\nData: {data_summary}"
        st.session_state.analyst_report = run_agent("analyst", prompt_analyst, model)
        if st.session_state.analyst_report is None:
            status.update(label="❌ Analyst failed", state="error")
            st.stop()
        st.write("✅ Analyst report ready")
        
        # Step 3: Policy Maker Agent
        status.update(label="⚙️ Agent 2 (Policy Maker) is drafting municipal protocols...", state="running")
        prompt_policy = f"System: {agents['policymaker']['role']}\nTask: {agents['policymaker']['task']}\nContext: {st.session_state.analyst_report}"
        st.session_state.policy_protocol = run_agent("policymaker", prompt_policy, model)
        if st.session_state.policy_protocol is None:
            status.update(label="❌ Policy Maker failed", state="error")
            st.stop()
        st.write("✅ Municipal protocol drafted")
        
        # Step 4: PR Director Agent
        status.update(label="📢 Agent 3 (PR Director) is formatting public communications...", state="running")
        prompt_pr = f"System: {agents['communicator']['role']}\nTask: {agents['communicator']['task']}\nContext: {st.session_state.policy_protocol}"
        st.session_state.public_advisory = run_agent("communicator", prompt_pr, model)
        if st.session_state.public_advisory is None:
            status.update(label="❌ PR Director failed", state="error")
            st.stop()
        st.write("✅ Public advisory ready")
        
        # Step 5: Localization (Translation)
        status.update(label="🌍 Translating advisory to Kannada...", state="running")
        st.session_state.kannada_text = translate_text(st.session_state.public_advisory, target_lang="kn")
        if st.session_state.kannada_text is None:
            status.update(label="❌ Translation failed", state="error")
            st.stop()
        st.write("✅ Kannada translation complete")
        
        # Step 6: Text-to-Speech
        status.update(label="🎙️ Generating audio broadcast...", state="running")
        st.session_state.audio_content = text_to_speech(
            st.session_state.kannada_text,
            language_code="kn-IN",
            voice_name=tts_voice
        )
        if st.session_state.audio_content is None:
            status.update(label="❌ TTS failed", state="error")
            st.stop()
        st.write("✅ Audio ready")
        
        status.update(label="🎉 Multi-agent analysis complete!", state="complete")
    
    st.toast("All agents have finished!", icon="✅")
    st.balloons()

# ======================== Display Results in Tabs ========================
st.divider()

if st.session_state.forecast_df is not None:
    # Use Tabs instead of expanders for a much cleaner UI
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Data Forecast", "🧠 Agent Analysis", "📱 Public Comms", "🇮🇳 Local Broadcast"])
    
    with tab1:
        st.subheader("Water Level Forecast")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Min Forecast (TMC)", f"{st.session_state.forecast_df['forecast_value'].min():.1f}")
        with col2:
            st.metric("Max Forecast (TMC)", f"{st.session_state.forecast_df['forecast_value'].max():.1f}")
        with col3:
            st.metric("Forecast Horizon", f"{len(st.session_state.forecast_df)} days")
        
        st.line_chart(st.session_state.forecast_df.set_index("date"))

    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("📋 Data Analyst Report")
            if st.session_state.analyst_report:
                st.info(st.session_state.analyst_report)
                st.download_button(
                    label="📥 Download Analyst Report",
                    data=st.session_state.analyst_report,
                    file_name=f"analyst_report_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    key="download_analyst"
                )
        with col_b:
            st.subheader("🏛️ Municipal Policy Protocol")
            if st.session_state.policy_protocol:
                st.warning(st.session_state.policy_protocol)
                st.download_button(
                    label="📥 Download Policy Protocol",
                    data=st.session_state.policy_protocol,
                    file_name=f"policy_protocol_{datetime.now().strftime('%Y%m%d')}.txt",
                    mime="text/plain",
                    key="download_policy"
                )

    with tab3:
        st.subheader("📱 Public Advisory & Social Media Draft")
        if st.session_state.public_advisory:
            st.success(st.session_state.public_advisory)
            st.download_button(
                label="📥 Download Advisory",
                data=st.session_state.public_advisory,
                file_name=f"public_advisory_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                key="download_advisory"
            )

    with tab4:
        st.subheader("🔊 Localized Kannada Broadcast")
        if st.session_state.audio_content:
            st.audio(st.session_state.audio_content, format="audio/mp3")
            st.download_button(
                label="📥 Download MP3 Audio",
                data=st.session_state.audio_content,
                file_name=f"audio_broadcast_{datetime.now().strftime('%Y%m%d')}.mp3",
                mime="audio/mpeg",
                key="download_audio"
            )
        if st.session_state.kannada_text:
            st.info(st.session_state.kannada_text)
            st.download_button(
                label="📥 Download Kannada Text",
                data=st.session_state.kannada_text,
                file_name=f"kannada_broadcast_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                key="download_kannada"
            )
else:
    st.info("👈 Set your parameters in the sidebar and click the **Initialize** button above to start the multi-agent analysis.")

# Footer
st.divider()
st.markdown("<div style='text-align: center; color: gray;'>Powered by Google Cloud | BigQuery ML | Vertex AI Gemini | Translation API | Text-to-Speech</div>", unsafe_allow_html=True)