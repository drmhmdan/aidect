import tkinter as tk
from tkinter import scrolledtext, messagebox
from transcriber import Transcriber
from summarizer import Summarizer
from multiprocessing import Queue
import os
import time

class App:
    def __init__(self, root):
        self.root = root
        root.title("Real-time Transcription")

        self.session_name_label = tk.Label(root, text="Session Name:")
        self.session_name_label.pack()

        self.session_name_entry = tk.Entry(root)
        self.session_name_entry.pack()

        self.start_button = tk.Button(root, text="Start Session", command=self.start_session)
        self.start_button.pack()

        self.stop_button = tk.Button(root, text="Stop Session", command=self.stop_session, state=tk.DISABLED)
        self.stop_button.pack()

        self.transcription_label = tk.Label(root, text="Transcription:")
        self.transcription_label.pack()

        self.transcription_text = scrolledtext.ScrolledText(root, wrap=tk.WORD)
        self.transcription_text.pack()

        self.transcriber = Transcriber()
        if not os.path.exists("api_key.txt"):
            messagebox.showerror("API Key Not Found", "Please create a file named api_key.txt and add your Gemini API key to it.")
            self.root.destroy()
        else:
            self.summarizer = Summarizer()

        self.transcription_queue = Queue()

    def start_session(self):
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.transcriber.start(self.transcription_queue)
        self.root.after(100, self.check_queue)

    def stop_session(self):
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.transcriber.stop()

        transcription = self.transcription_text.get("1.0", tk.END)
        summary = self.summarizer.summarize(transcription)

        session_name = self.session_name_entry.get()
        if not session_name:
            session_name = "session"

        timestamp = time.strftime("%Y%m%d-%H%M%S")

        transcription_filename = f"{session_name}_{timestamp}_transcription.txt"
        summary_filename = f"{session_name}_{timestamp}_summary.txt"

        with open(transcription_filename, "w", encoding="utf-8") as f:
            f.write(transcription)

        with open(summary_filename, "w", encoding="utf-8") as f:
            f.write(summary)

        messagebox.showinfo("Session Saved", f"Transcription saved to {transcription_filename}\nSummary saved to {summary_filename}")

    def check_queue(self):
        while not self.transcription_queue.empty():
            text = self.transcription_queue.get()
            self.transcription_text.insert(tk.END, text)
        self.root.after(100, self.check_queue)

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
