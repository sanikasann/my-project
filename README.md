import tkinter as tk
from tkinter import *
from tkinter import ttk,messagebox

import cv2
import os
import sqlite3
import numpy as np
import requests

from PIL import Image

ESP32_IP="10.224.169.96"

DB_NAME="database.db"
CASCADE="haarcascade_frontalface_default.xml"

# ==================================================
# DATABASE
# ==================================================

def init_db():

    conn=sqlite3.connect(DB_NAME)

    cur=conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users
    (
        id INTEGER PRIMARY KEY,
        name TEXT
    )
    """)

    conn.commit()
    conn.close()


# ==================================================
# SAVE USER
# ==================================================

def save_user(uid,name):

    conn=sqlite3.connect(DB_NAME)

    cur=conn.cursor()

    cur.execute(
    "INSERT OR REPLACE INTO users(id,name) VALUES (?,?)",
    (uid,name)
    )

    conn.commit()
    conn.close()


# ==================================================
# GET NAME
# ==================================================

def get_name(uid):

    conn=sqlite3.connect(DB_NAME)

    cur=conn.cursor()

    cur.execute(
    "SELECT name FROM users WHERE id=?",
    (uid,)
    )

    row=cur.fetchone()

    conn.close()

    if row:
        return row[0]

    return "Unknown"


# ==================================================
# CAPTURE IMAGES
# ==================================================

def capture_images():

    uid=id_entry.get()
    name=name_entry.get()

    if uid=="" or name=="":
        messagebox.showerror(
        "Error",
        "Enter ID and Name"
        )
        return

    save_user(uid,name)

    path=f"dataset/{uid}"

    os.makedirs(path,exist_ok=True)

    detector=cv2.CascadeClassifier(CASCADE)

    cam=cv2.VideoCapture(0)

    count=0

    status_var.set(
    "Capturing images..."
    )

    while True:

        ret,img=cam.read()

        gray=cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
        )

        faces=detector.detectMultiScale(
        gray,
        1.3,
        5
        )

        for (x,y,w,h) in faces:

            count+=1

            cv2.imwrite(
            f"{path}/{count}.jpg",
            gray[y:y+h,x:x+w]
            )

            cv2.rectangle(
            img,
            (x,y),
            (x+w,y+h),
            (255,0,0),
            2
            )

        cv2.imshow(
        "Collecting Faces",
        img
        )

        if cv2.waitKey(1)==13 or count>=100:
            break

    cam.release()
    cv2.destroyAllWindows()

    status_var.set(
    "Image collection completed"
    )


# ==================================================
# TRAIN MODEL
# ==================================================

def train_model():

    recognizer=cv2.face.LBPHFaceRecognizer_create()

    detector=cv2.CascadeClassifier(
    CASCADE
    )

    faceSamples=[]
    ids=[]

    for root,dirs,files in os.walk(
    "dataset"
    ):

        for file in files:

            if file.endswith(".jpg"):

                path=os.path.join(
                root,
                file
                )

                uid=int(
                os.path.basename(root)
                )

                img=Image.open(
                path
                ).convert('L')

                img_np=np.array(
                img,
                'uint8'
                )

                faces=detector.detectMultiScale(
                img_np
                )

                for (x,y,w,h) in faces:

                    faceSamples.append(
                    img_np[y:y+h,x:x+w]
                    )

                    ids.append(uid)

    os.makedirs(
    "trainer",
    exist_ok=True
    )

    recognizer.train(
    faceSamples,
    np.array(ids)
    )

    recognizer.save(
    "trainer/trainer.yml"
    )

    status_var.set(
    "Training completed"
    )

    messagebox.showinfo(
    "Success",
    "Model Trained"
    )


# ==================================================
# UNLOCK DOOR
# ==================================================

def unlock_door():

    try:

        requests.get(
        f"http://{ESP32_IP}/unlock",
        timeout=3
        )

    except:
        pass


# ==================================================
# START RECOGNITION
# ==================================================

def start_recognition():

    recognizer=cv2.face.LBPHFaceRecognizer_create()

    recognizer.read(
    "trainer/trainer.yml"
    )

    faceCascade=cv2.CascadeClassifier(
    CASCADE
    )

    cam=cv2.VideoCapture(0)

    while True:

        ret,img=cam.read()

        gray=cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
        )

        faces=faceCascade.detectMultiScale(
        gray,
        1.2,
        5
        )

        for(x,y,w,h) in faces:

            uid,confidence=recognizer.predict(
            gray[y:y+h,x:x+w]
            )

            if confidence < 45:

                name=get_name(uid)

                unlock_door()

                text=f"{name}"

            else:

                text="Unknown"

            cv2.rectangle(
            img,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
            )

            cv2.putText(
            img,
            text,
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
            )

        cv2.imshow(
        "Face Recognition",
        img
        )

        if cv2.waitKey(1)==27:
            break

    cam.release()
    cv2.destroyAllWindows()


# ==================================================
# GUI
# ==================================================

init_db()

root=tk.Tk()

root.title(
"Face Recognition Door Lock"
)

root.geometry("500x350")

Label(
root,
text="Face Recognition Door Lock System",
font=("Arial",16,"bold")
).pack(pady=10)

Label(root,text="User ID").pack()

id_entry=Entry(root,width=30)
id_entry.pack()

Label(root,text="Name").pack()

name_entry=Entry(root,width=30)
name_entry.pack()

Button(
root,
text="Capture Images",
width=25,
command=capture_images
).pack(pady=10)

Button(
root,
text="Train Model",
width=25,
command=train_model
).pack(pady=10)

Button(
root,
text="Start Recognition",
width=25,
command=start_recognition
).pack(pady=10)

status_var=StringVar()

status_var.set("Ready")

Label(
root,
textvariable=status_var,
fg="blue"
).pack(pady=10)

root.mainloop()
