
import streamlit as st
import groq_reports
import detection
import ppe_extra
import glove_detection
from PIL import Image, ImageChops, ImageDraw


st.set_page_config(
    page_title="SafeSite AI",
    page_icon="🦺",
    layout="wide"
)


@st.cache_resource
def load_ppe_model():
    return detection.load_detection_model()


@st.cache_resource
def load_extra_model():
    return ppe_extra.load_extra_model()


@st.cache_resource
def load_glove_model():
    return glove_detection.load_glove_model()



def combined_image(image, detections, *layers):
    """Draw helmet/vest boxes, then add the glove, shield and shoe boxes."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for d in detections:
        if d["label"] == "Person":
            continue
        colour = "red" if d["label"].startswith("no_") else "blue"
        draw.rectangle(d["bbox"], outline=colour, width=3)
        x, y = d["bbox"][:2]
        draw.text((x, max(0, y - 14)), d["label"], fill=colour)
    for layer in layers:
        if layer is not None:
            # copy only the pixels that differ from the original photo
            changed = ImageChops.difference(layer, image).convert("L")
            canvas.paste(layer, mask=changed.point(lambda p: 255 if p else 0))
    return canvas


st.title("🦺 SafeSite AI")
st.subheader("AI-Powered Construction Worker Safety Monitoring")

st.write(
    "Monitor construction site safety, inspect PPE, "
    "and generate AI-powered safety reports."
)

face_shield_required = st.sidebar.checkbox(
    "Face shield required (welding, grinding, cutting)", value=True
)

st.divider()

st.header("📤 Upload Construction Site Image")

uploaded_file = st.file_uploader(
    "Choose a construction site image",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Construction Site Image",
        use_container_width=True
    )

    st.success("Image uploaded successfully!")

    if st.button("Run AI Detection"):

        with st.spinner("Detecting workers and PPE..."):

            try:
                model = load_ppe_model()

                result = detection.detect_ppe_core(
                    image=image,
                    model=model
                )

                persons = [
                    d["bbox"] for d in result["detections"]
                    if d["label"] == "Person"
                ]
                st.session_state["extra_result"] = ppe_extra.detect_extra(
                    image, load_extra_model(), persons
                )
                result["original"] = image
                st.session_state["detection_result"] = result

                glove_model = load_glove_model()

                glove_result = glove_detection.detect_gloves(
                    image=image,
                    model=glove_model,
                    conf_threshold=0.30
                )

                st.session_state["glove_result"] = glove_result


                st.session_state.pop("guidance", None)
                st.session_state.pop("report", None)

                st.success("AI Detection completed!")

            except Exception as error:
                st.error(f"Detection failed: {error}")


st.divider()

st.header("🦺 PPE Inspection Dashboard")


if "detection_result" in st.session_state:

    result = st.session_state["detection_result"]

    st.subheader("🔍 AI Detection Results")

    # PPE items
    ppe_items = {
        "Safety Helmet": "helmet",
        "Safety Vest": "safety_vest",
        "Safety Gloves": "gloves",
        "Face Shield": "face_shield",
        "Safety Footwear": "safety_shoes"
    }
    inspection_data = {}

    # Helmet inspection
    helmet_statuses = list(
        result.get("helmet_status", {}).values()
    )

    if "Missing" in helmet_statuses:
        inspection_data["helmet"] = "Missing"

    elif helmet_statuses and all(
        status == "Detected" for status in helmet_statuses
    ):
        inspection_data["helmet"] = "Detected"

    elif "Uncertain" in helmet_statuses:
        inspection_data["helmet"] = "Uncertain"

    else:
        inspection_data["helmet"] = "Uncertain"

    # Vest: from the helmet/vest model
    vest = result["counts"].get("vest", 0)
    no_vest = result["counts"].get("no_vest", 0)
    if vest and no_vest:
        inspection_data["safety_vest"] = "Partially Missing"
    elif no_vest:
        inspection_data["safety_vest"] = "Missing"
    elif vest:
        inspection_data["safety_vest"] = "Detected"
    else:
        inspection_data["safety_vest"] = "Uncertain"

    # Face shield and footwear
    extra = st.session_state.get("extra_result", {})
    details = {}
    for key in ("face_shield", "safety_shoes"):
        inspection_data[key], details[key] = extra.get(
            key, ("Not assessed", "")
        )

    if not face_shield_required:
        inspection_data["face_shield"] = "Not required"
        details["face_shield"] = ""

    # Dedicated Gloves detection result
    glove_result = st.session_state.get("glove_result", {})

    inspection_data["gloves"] = glove_result.get(
        "status", "Not assessed"
    )

    st.image(
        combined_image(
            result["original"],
            result["detections"],
            glove_result.get("annotated_image"),
            extra.get("annotated_image"),
        ),
        caption="AI Annotated Construction Site (all PPE checks)",
        use_container_width=True
    )

    # Display PPE dashboard
    st.subheader("Automatic PPE Inspection")

    col1, col2 = st.columns(2)

    for index, (label, key) in enumerate(ppe_items.items()):

        with (col1 if index % 2 == 0 else col2):

            st.write(
                f"**{label}:** {inspection_data[key]}"
            )
            if details.get(key):
                st.caption(details[key])

    st.session_state["inspection_data"] = inspection_data

    st.divider()

    # Generate safety guidance
    if st.button(
        "Generate Safety Inspection",
        type="primary"
    ):

        try:
            guidance = groq_reports.generate_safety_guidance(
                inspection_data
            )

            st.session_state["guidance"] = guidance

            st.success("Safety inspection completed!")

        except Exception as error:
            st.error(f"Safety guidance failed: {error}")


# Display guidance and report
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

        try:
            api_key = st.secrets["GROQ_API_KEY"]

            report = groq_reports.generate_safety_report(
                st.session_state["inspection_data"],
                language=language,
                api_key=api_key
            )

            st.session_state["report"] = report

        except Exception as error:
            st.error(f"Report generation failed: {error}")

    if "report" in st.session_state:

        st.write(st.session_state["report"])

        st.download_button(
            "⬇️ Download TXT Report",
            data=st.session_state["report"],
            file_name="SafeSite_AI_Report.txt",
            mime="text/plain"
        )
