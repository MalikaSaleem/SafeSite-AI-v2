

import streamlit as st
import groq_reports

st.set_page_config(
    page_title="SafeSite AI",
    page_icon="🦺",
    layout="wide"
)

st.title("🦺 SafeSite AI")
st.subheader("AI-Powered Construction Worker Safety Monitoring")

st.write(
    "Monitor construction site safety, inspect PPE, "
    "and generate AI-powered safety reports."
)

st.divider()

st.header("📤 Upload Construction Site Image")

uploaded_file = st.file_uploader(
    "Choose a construction site image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file:
    st.image(
        uploaded_file,
        caption="Uploaded Construction Site Image",
        use_container_width=True
    )
    st.success("Image uploaded successfully!")

st.divider()

st.header("🦺 PPE Inspection Dashboard")

st.warning(
    "Demo Mode: PPE statuses are entered manually. "
    "Automatic AI image detection is not connected yet."
)

ppe_items = {
    "Helmet": "helmet",
    "Safety Vest": "safety_vest",
    "Gloves": "gloves",
    "Safety Shoes": "safety_shoes",
    "Goggles": "goggles",
    "Ear Protection": "ear_protection",
    "Safety Harness": "safety_harness",
    "Safety Mask": "safety_mask"
}

statuses = [
    "Detected",
    "Missing",
    "Uncertain",
    "Not assessed"
]

inspection_data = {}

col1, col2 = st.columns(2)

for index, (label, key) in enumerate(ppe_items.items()):
    with (col1 if index % 2 == 0 else col2):
        inspection_data[key] = st.selectbox(
            label,
            statuses,
            key=key
        )

st.divider()

if st.button("Generate Safety Inspection", type="primary"):
    guidance = groq_reports.generate_safety_guidance(
        inspection_data
    )

    st.session_state["inspection_data"] = inspection_data
    st.session_state["guidance"] = guidance

    st.success("Safety inspection completed!")

if "guidance" in st.session_state:
    st.header("⚠️ Safety Guidance")

    st.write(st.session_state["guidance"])

    st.divider()
    st.header("📄 AI Safety Report")

    language = st.selectbox(
        "Select Report Language",
        ["English", "Urdu"]
    )

    if st.button("Generate AI Report"):
        report = groq_reports.generate_safety_report(
            st.session_state["inspection_data"],
            language=language
        )

        st.session_state["report"] = report

    if "report" in st.session_state:
        st.write(st.session_state["report"])

        st.download_button(
            "⬇️ Download TXT Report",
            data=st.session_state["report"],
            file_name="SafeSite_AI_Report.txt",
            mime="text/plain"
        )
