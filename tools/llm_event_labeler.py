import pandas as pd
import os
from google import genai
from google.genai import types

import time
import argparse
import re
import prompts.prompts as prompts

class LLMEventLabeler:
	def __init__(self, log_filepath, output_filepath):
		self._log_filepath = log_filepath
		self._output_filepath = output_filepath
		self._event_descriptions = []
		self._llm_ratings = []

		if not os.path.exists(self._log_filepath):
			raise FileNotFoundError(f"Log file not found: {self._log_filepath}")

		self._gemini = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

	def _load_events_from_log(self):
		"""Loads event descriptions from the log file."""
		encodings_to_try = ['utf-8', 'latin-1', 'cp1252', 'utf-16'] # Common encodings to try
		loaded_events = None
		last_exception = None

		for encoding in encodings_to_try:
			try:
				with open(self._log_filepath, 'r', encoding=encoding) as f:
					loaded_events = [re.sub(r'(?i)the user', "Twilli", line.strip()) for line in f if line.strip()]
				print(f"Successfully loaded events from {self._log_filepath} using encoding: {encoding}")
				break # If successful, break out of the loop

			except UnicodeDecodeError as e:
				last_exception = e # Store the exception to report if all encodings fail
				print(f"Tried encoding '{encoding}' - UnicodeDecodeError: {e}")

			except Exception as e: # Catch other potential file opening errors
				raise Exception(f"Error loading events from log file with encoding '{encoding}': {e}")

		if loaded_events is None: # If loop completed without success
			if last_exception:
				raise Exception(f"Failed to load events from {self._log_filepath} after trying multiple encodings. Last error: {last_exception}")
			else: # Should not reach here in normal file reading scenario, but for completeness
				raise Exception(f"Failed to load events from {self._log_filepath} for an unknown reason.")
		else:
			self._event_descriptions = loaded_events
			print(f"Loaded {len(self._event_descriptions)} events from {self._log_filepath}")

	def _get_llm_rating(self, event_description):
		try:
			response = self._gemini.models.generate_content(
				model="gemini-2.0-flash",
				contents=event_description,
				config=types.GenerateContentConfig(
					system_instruction=prompts.EVENT_CLASSIFIER,
					temperature=1.0)
			)
			llm_output = response.text

			try:
				rating = int(llm_output)
				if 1 <= rating <= 5:
					return rating
				else:
					print(f"Warning: LLM returned rating outside of 1-5 range: '{llm_output}' for event: '{event_description}'. Treating as None.")
					return None # Treat as invalid if outside range
			except ValueError:
				print(f"Warning: LLM returned non-integer rating: '{llm_output}' for event: '{event_description}'. Treating as None.")
				return None # Handle cases where LLM doesn't return an integer

		except Exception as e:
			print(f"Error getting LLM rating for event: '{event_description}'. Error: {e}")
			return None # Handle API errors, rate limits, etc.

	def _process_events_and_get_ratings(self):
		"""Processes all loaded events and obtains LLM ratings."""
		self._llm_ratings = []
		for i, event_description in enumerate(self._event_descriptions):
			rating = self._get_llm_rating(event_description)
			self._llm_ratings.append(rating)
			print(f"Processed event {i+1}/{len(self._event_descriptions)}, Event: '{event_description[:50]}...', Rating: {rating}") # Show progress, truncate long events
			time.sleep(0.02) # Simple rate limiting to avoid overwhelming API, adjust or remove if needed.

	def _save_labeled_data_to_csv(self):
		"""Saves the event descriptions and LLM ratings to a CSV file."""
		if not self._event_descriptions or not self._llm_ratings:
			print("Warning: No events or ratings to save. Please load events and process them first.")
			return

		if len(self._event_descriptions) != len(self._llm_ratings):
			print("Error: Mismatch in number of event descriptions and ratings. Saving might be incomplete.")

		df = pd.DataFrame({'description': self._event_descriptions, 'noteworthiness': self._llm_ratings})

		try:
			df.to_csv(self._output_filepath, index=False, encoding='utf-8')
			print(f"Labeled data saved to {self._output_filepath}")

		except Exception as e:
			raise Exception(f"Error saving labeled data to CSV: {e}")

	def run_labeling_pipeline(self):
		"""Runs the complete labeling pipeline: load, process, rate, save."""
		try:
			self._load_events_from_log()
			self._process_events_and_get_ratings()
			self._save_labeled_data_to_csv()
			print("LLM Event Labeling Pipeline completed successfully.")

		except Exception as e:
			print(f"LLM Event Labeling Pipeline failed. Error: {e}")


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="LLM event labeler")
	parser.add_argument("--log_filepath", "-l", type=str, help="Path to the log file containing events", required=True) # Made optional for proofreading mode
	parser.add_argument("--output_filepath", "-o", type=str, help="Path to the output csv file where we store the labeled data", required=True) # Made optional for proofreading mode

	args = parser.parse_args()

	labeler = LLMEventLabeler(
		log_filepath=args.log_filepath,
		output_filepath=args.output_filepath,
	)

	labeler.run_labeling_pipeline()