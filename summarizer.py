import google.generativeai as genai
import os

class Summarizer:
    def __init__(self, api_key_path="api_key.txt", system_instruction_path="system_instruction.txt"):
        try:
            with open(api_key_path, "r") as f:
                self.api_key = f.read().strip()
        except FileNotFoundError:
            raise Exception(f"API key file not found at {api_key_path}. Please create this file and add your Gemini API key.")

        try:
            with open(system_instruction_path, "r") as f:
                self.system_instruction = f.read().strip()
        except FileNotFoundError:
            raise Exception(f"System instruction file not found at {system_instruction_path}. Please create this file and add your system instruction.")

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-pro')

    def summarize(self, text):
        prompt = f"{self.system_instruction}\n\n{text}"
        response = self.model.generate_content(prompt)
        return response.text
