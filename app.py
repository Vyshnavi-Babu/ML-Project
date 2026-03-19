import streamlit as st
import pickle
from PIL import Image
def main():
    if 'reset_count' not in st.session_state:
        st.session_state.reset_count = 0
    if st.button("🗑️ CLEAR ALL INPUTS", key="clear_unique"):
        st.session_state.reset_count += 1
        st.rerun()
    page_bg_img=""" <style> .stApp {background-image:linear-gradient( 181.2deg,  rgba(181,239,249,1) 10.5%, rgba(254,254,254,1) 86.8% );} <style>"""
    st.markdown(page_bg_img,unsafe_allow_html=True)
    st.markdown("""
    <style>
    h1 {
        font-size: 4rem !important;
        font-family: 'Playfair Display', serif !important;
        color: #FF6B6B !important;
        text-align: center !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1) !important;}
        button[kind="primary"] {background-color: #2196F3 !important; color: white !important;}
    </style>
    """, unsafe_allow_html=True)
    st.set_page_config(layout="wide", page_title="CANINE HEALTH PREDICTION")
    st.title(":blue[🐶  CANINE HEALTH PREDICTION  🔍]")
    img=Image.open("images.jpg")
    col1,col2,col3=st.columns([1,2,1])
    with col2:
        st.image(img,width=500)
    encoder=pickle.load(open("encoder_.sav","rb"))
    breed=st.segmented_control("Breed 🐕",options=['Australian Shepherd','Dachshund','Chihuahua','Siberian Husky','Boxer',
        'Labrador Retriever','Bulldog','Rottweiler','German Shepherd','Golden Retriever','Poodle','Doberman',
        'Great Dane','Beagle','Yorkshire Terrier'],key=f'breed_{st.session_state.reset_count}')
    breed_size=st.segmented_control("Breed Size➕",options=['Medium','Large','Small'],key=f'breed_size_{st.session_state.reset_count}')
    sex=st.segmented_control("Sex ♂️♀️",options=['Male','Female'],key=f'sex_{st.session_state.reset_count}')
    diet=st.segmented_control("Diet 🍗",options=['Wet food','Home cooked','Special diet','Hard food'],key=f'diet_{st.session_state.reset_count}')
    food_brand=st.segmented_control("Food Brand 🦴",options=['Wellness','Special','Purina','Iams','Blue Buffalo',
                                                  'Royal Canin','Nutro','Pedigree',"Hill's Science"],key=f'food_brand_{st.session_state.reset_count}')
    other_pets_in_households=st.segmented_control("Other Pets in Household 🐕🐈",options=['No','Yes'],key=f'other_pets_in_households_{st.session_state.reset_count}')
    medications=st.segmented_control("Medications 💊",options=['Yes','No'],key=f'medications_{st.session_state.reset_count}')
    seizures=st.segmented_control("Seizures 🦠",options=['No','Yes'],key=f'seizures_{st.session_state.reset_count}')
    age=st.text_input("Age 🦮📊",key=f"age_{st.session_state.reset_count}")
    weight=st.text_input("Weight (lbs) 🐾⚖️",key=f'weight_{st.session_state.reset_count}')
    daily_walk_distance=st.text_input("Daily Walk Distance (miles)🐾",key=f"daily_walk_distance_{st.session_state.reset_count}")
    hours_of_sleep=st.text_input("Hours of Sleep 🐶💤",key=f'hours_of_sleep_{st.session_state.reset_count}')
    play_time=st.text_input("Play Time (hrs)🧸",key=f'play_time_{st.session_state.reset_count}')
    annual_vet_visits=st.text_input("Annual Vet Visits 🩺📅",key=f'annual_vet_visits_{st.session_state.reset_count}')
    temperature=st.text_input("Average Temperature (F)🌡",key=f'temperature_{st.session_state.reset_count}')
    scaler=pickle.load(open("scaler_.sav","rb"))
    model=pickle.load(open("model_sm_os.sav","rb"))
    if st.button("PREDICT", use_container_width=True, type="primary"):
        bd = encoder[0].transform([breed]).item()
        bs = encoder[1].transform([breed_size]).item()
        sx = encoder[2].transform([sex]).item()
        dt = encoder[3].transform([diet]).item()
        fb = encoder[4].transform([food_brand]).item()
        pw = encoder[5].transform([other_pets_in_households]).item()
        md = encoder[6].transform([medications]).item()
        sz = encoder[7].transform([seizures]).item()
        features = [bd, bs, sx, age, weight, dt, fb, daily_walk_distance, pw, md, sz, hours_of_sleep, play_time,
                        annual_vet_visits, temperature]
        result = model.predict(scaler.transform([features]))[0]
        if result == 0:
            st.error("❌ Not Healthy")
        else:
            st.success("✅ Healthy")
main()