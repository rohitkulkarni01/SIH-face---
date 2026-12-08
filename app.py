import json
import os
import cv2
import face_recognition
import gradio as gr
import numpy as np
import requests
import spaces
from ddgs import DDGS
from PIL import Image

PROFILES_FILE = "profiles.json"
FACES_DIR = "known_faces"
os.makedirs(FACES_DIR, exist_ok=True)


def load_database():
    if os.path.exists(PROFILES_FILE):
        with open(PROFILES_FILE, "r", encoding="utf-8") as f:
            profiles = json.load(f)
    else:
        profiles = {}

    encodings = []
    metadata_list = []

    for filename, info in profiles.items():
        img_path = os.path.join(FACES_DIR, filename)
        if not os.path.exists(img_path):
            continue
        image = face_recognition.load_image_file(img_path)
        face_encs = face_recognition.face_encodings(image)
        if face_encs:
            encodings.append(face_encs[0])
            metadata_list.append(info)

    return encodings, metadata_list


known_encodings, known_metadata = load_database()


def fetch_web_data(person_name, saved_links):
    """Fetches Wikipedia bio + live web search links for a matched person."""
    bio = ""
    collected_links = []

    # 1. Add any manually saved links first
    for url in saved_links:
        if url not in collected_links:
            collected_links.append((url, url))

    # 2. Fetch live Wikipedia summary
    try:
        slug = person_name.replace(" ", "_")
        wiki_api = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        resp = requests.get(wiki_api, headers={"User-Agent": "SIH-Face-WebLookup/1.0"}, timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            bio = data.get("extract", "")
            page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
            if page_url and not any(u == page_url for _, u in collected_links):
                collected_links.insert(0, (f"Wikipedia: {person_name}", page_url))
    except Exception:
        pass

    # 3. Query live web search links via DDGS
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(person_name, max_results=4))
            for r in results:
                title = r.get("title", "Web Result")
                href = r.get("href", "")
                if href and not any(u == href for _, u in collected_links):
                    collected_links.append((title, href))
                if not bio and r.get("body"):
                    bio = r.get("body")
    except Exception:
        pass

    return bio or "Verified identity matched in database.", collected_links[:5]


@spaces.GPU(duration=20)
def identify_person(uploaded_image, tolerance=0.55):
    if uploaded_image is None:
        return None, "Please upload an image containing a face."

    rgb_img = np.array(uploaded_image.convert("RGB"))
    annotated = rgb_img.copy()

    face_locations = face_recognition.face_locations(rgb_img, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_img, face_locations)

    if not face_encodings:
        return uploaded_image, "### No Face Detected\nUpload a clearer, front-facing photo."

    results_md = []

    for idx, ((top, right, bottom, left), face_enc) in enumerate(zip(face_locations, face_encodings), start=1):
        name = "Unknown Person"
        confidence_str = "N/A"
        box_color = (220, 53, 69)  # Red for unknown
        details_block = (
            "No exact match found in the indexed gallery. "
            "Switch to the **Enroll New Face + Web Links** tab to add this person and test immediately."
        )

        if known_encodings:
            distances = face_recognition.face_distance(known_encodings, face_enc)
            best_idx = int(np.argmin(distances))
            best_distance = float(distances[best_idx])

            if best_distance <= tolerance:
                person = known_metadata[best_idx]
                name = person.get("name", "Matched Identity")
                confidence = max(0.0, (1.0 - best_distance) * 100)
                confidence_str = f"{confidence:.1f}%"
                box_color = (40, 167, 69)  # Green for match

                bio, web_links = fetch_web_data(name, person.get("links", []))
                links_md = "\n".join([f"- [{title}]({url})" for title, url in web_links])

                details_block = (
                    f"**Role / Title:** {person.get('role', 'Verified Subject')}\n\n"
                    f"**Live Web Summary:** {bio}\n\n"
                    f"**Corresponding Web Links:**\n{links_md}"
                )

        # Draw bounding box & label
        cv2.rectangle(annotated, (left, top), (right, bottom), box_color, 3)
        cv2.rectangle(annotated, (left, bottom - 32), (right, bottom), box_color, cv2.FILLED)
        cv2.putText(
            annotated,
            f"{name} ({confidence_str})",
            (left + 6, bottom - 8),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (255, 255, 255),
            1,
        )

        results_md.append(
            f"### Face #{idx}: {name}\n"
            f"- **Match Confidence:** `{confidence_str}`\n\n"
            f"{details_block}"
        )

    return Image.fromarray(annotated), "\n\n---\n\n".join(results_md)


def enroll_new_person(new_image, full_name, role, web_links_text):
    global known_encodings, known_metadata

    if new_image is None or not full_name.strip():
        return "Provide both a clear single-face photo and a full name."

    rgb_img = np.array(new_image.convert("RGB"))
    encs = face_recognition.face_encodings(rgb_img)
    if not encs:
        return "No face detected in the uploaded image. Try a clearer front-facing photo."

    safe_filename = f"{full_name.strip().lower().replace(' ', '_')}.jpg"
    save_path = os.path.join(FACES_DIR, safe_filename)
    new_image.convert("RGB").save(save_path)

    links = [line.strip() for line in web_links_text.splitlines() if line.strip()]

    profiles = {}
    if os.path.exists(PROFILES_FILE):
        with open(PROFILES_FILE, "r", encoding="utf-8") as f:
            profiles = json.load(f)

    profiles[safe_filename] = {
        "name": full_name.strip(),
        "role": role.strip() or "Enrolled Subject",
        "links": links,
    }

    with open(PROFILES_FILE, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)

    known_encodings, known_metadata = load_database()
    return f"Enrolled **{full_name.strip()}** ({len(known_encodings)} faces indexed). Switch to **Identify Face** to test!"


with gr.Blocks(title="Face Recognition & Live Web Identity Lookup") as demo:
    gr.Markdown(
        "# Face Recognition & Live Web Identity Lookup\n"
        "Upload any photo to extract 128-D `dlib` facial embeddings, match against indexed identities, and retrieve live web summaries and URLs."
    )

    with gr.Tab("Identify Face"):
        with gr.Row():
            with gr.Column():
                input_img = gr.Image(type="pil", label="Upload Image to Identify")
                tolerance_slider = gr.Slider(
                    minimum=0.35,
                    maximum=0.70,
                    value=0.55,
                    step=0.05,
                    label="Match Distance Threshold (Lower = Stricter)",
                )
                search_btn = gr.Button("Match Face & Fetch Web Links", variant="primary")
            with gr.Column():
                output_img = gr.Image(type="pil", label="Annotated Detection Output")
                output_info = gr.Markdown()

        search_btn.click(
            fn=identify_person,
            inputs=[input_img, tolerance_slider],
            outputs=[output_img, output_info],
        )

    with gr.Tab("Enroll New Face + Web Links"):
        gr.Markdown("Add a new person's photo and optional custom URLs to test live matching + automatic web lookup.")
        with gr.Row():
            with gr.Column():
                enroll_img = gr.Image(type="pil", label="Reference Face Photo")
                enroll_name = gr.Textbox(label="Full Name", placeholder="e.g., Virat Kohli")
                enroll_role = gr.Textbox(label="Role / Title", placeholder="e.g., Indian Cricketer")
                enroll_links = gr.Textbox(
                    label="Custom Web Links (Optional — one URL per line)",
                    placeholder="https://en.wikipedia.org/wiki/Virat_Kohli",
                    lines=2,
                )
                enroll_btn = gr.Button("Save Face to Index", variant="primary")
            with gr.Column():
                enroll_status = gr.Markdown()

        enroll_btn.click(
            fn=enroll_new_person,
            inputs=[enroll_img, enroll_name, enroll_role, enroll_links],
            outputs=[enroll_status],
        )

if __name__ == "__main__":
    demo.launch()