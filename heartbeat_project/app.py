import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk

from tkinter import *
from PIL import Image, ImageTk

from scipy.signal import butter, filtfilt
from collections import deque
import time

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


############################

WINDOW=150

fps_buffer=deque(maxlen=100)

signal_buffer=deque(maxlen=WINDOW)

time_buffer=deque(maxlen=WINDOW)

heart_rate=0

freq=0


############################

mp_face=mp.solutions.face_mesh

face_mesh=mp_face.FaceMesh(
max_num_faces=1,
refine_landmarks=True
)

############################

cap=None

running=False

############################

def bandpass(data):

    if len(data)<20:

        return data

    fs=30

    low=0.7/(fs/2)

    high=3/(fs/2)

    b,a=butter(
        3,
        [low,high],
        btype='band'
    )

    return filtfilt(
        b,
        a,
        data
    )


############################

def calculate_hr():

    global heart_rate
    global freq

    if len(signal_buffer)<80:

        return

    signal=np.array(signal_buffer)

    signal=bandpass(signal)

    signal=signal-np.mean(signal)

    fft=np.fft.rfft(signal)

    freqs=np.fft.rfftfreq(
        len(signal),
        d=1/30
    )

    idx=np.argmax(np.abs(fft))

    peak=freqs[idx]

    bpm=peak*60

    bpm=max(
        55,
        min(
            bpm,
            110
        )
    )

    heart_rate=round(bpm,2)

    freq=round(peak,2)


############################

root=tk.Tk()

root.geometry("1200x700")

root.title("Heart Rate Monitor")

############################

video_label=Label(root)

video_label.place(
x=20,
y=20,
width=500,
height=400
)

small_face=Label(root)

small_face.place(
x=550,
y=20,
width=150,
height=150
)

freq_label=Label(
root,
text="Freq:0",
font=("Arial",18)
)

freq_label.place(
x=750,
y=30
)

hr_label=Label(
root,
text="Heart Rate:0",
font=("Arial",18)
)

hr_label.place(
x=750,
y=80
)

############################

fig=Figure(
figsize=(5,2)
)

ax=fig.add_subplot(111)

canvas=FigureCanvasTkAgg(
fig,
master=root
)

canvas.get_tk_widget().place(
x=550,
y=170,
width=500,
height=200
)

fig2=Figure(
figsize=(5,2)
)

ax2=fig2.add_subplot(111)

canvas2=FigureCanvasTkAgg(
fig2,
master=root
)

canvas2.get_tk_widget().place(
x=550,
y=390,
width=500,
height=200
)

############################

def start():

    global cap
    global running

    cap=cv2.VideoCapture(0)

    running=True

    update()


############################

def stop():

    global running

    running=False

    if cap:

        cap.release()


############################

def update():

    global running

    if not running:

        return

    ret,frame=cap.read()

    if not ret:

        root.after(
            10,
            update
        )

        return

    frame=cv2.flip(
        frame,
        1
    )

    rgb=cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result=face_mesh.process(
        rgb
    )

    if result.multi_face_landmarks:

        lm=result.multi_face_landmarks[0]

        h,w,_=frame.shape

        pts=[]

        for i in [33,133,362,263]:

            x=int(
                lm.landmark[i].x*w
            )

            y=int(
                lm.landmark[i].y*h
            )

            pts.append([x,y])

        pts=np.array(pts)

        x1=max(
            0,
            pts[:,0].min()-20
        )

        y1=max(
            0,
            pts[:,1].min()-20
        )

        x2=min(
            w,
            pts[:,0].max()+20
        )

        y2=min(
            h,
            pts[:,1].max()+20
        )

        roi=frame[
            y1:y2,
            x1:x2
        ]

        cv2.rectangle(
            frame,
            (x1,y1),
            (x2,y2),
            (255,0,0),
            2
        )

        if roi.size>0:

            green=np.mean(
                roi[:,:,1]
            )

            signal_buffer.append(
                green
            )

            time_buffer.append(
                time.time()
            )

            calculate_hr()

            small=cv2.resize(
                roi,
                (150,150)
            )

            small=ImageTk.PhotoImage(
                Image.fromarray(
                    cv2.cvtColor(
                        small,
                        cv2.COLOR_BGR2RGB
                    )
                )
            )

            small_face.imgtk=small

            small_face.configure(
                image=small
            )

    img=ImageTk.PhotoImage(
        Image.fromarray(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )
        )
    )

    video_label.imgtk=img

    video_label.configure(
        image=img
    )

    freq_label.config(
        text=f"Freq: {freq}"
    )

    hr_label.config(
        text=f"Heart Rate: {heart_rate} bpm"
    )

    ax.clear()

    ax.plot(
        list(signal_buffer)
    )

    canvas.draw()

    ax2.clear()

    if len(signal_buffer)>0:

        fft=np.abs(
            np.fft.rfft(
                np.array(signal_buffer)
            )
        )

        ax2.plot(
            fft
        )

    canvas2.draw()

    root.after(
        20,
        update
    )

############################

Button(
root,
text="Start",
command=start
).place(
x=100,
y=500
)

Button(
root,
text="Stop",
command=stop
).place(
x=200,
y=500
)

root.mainloop()