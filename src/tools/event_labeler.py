import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd

import argparse
import re
import os
import sys

##########################################################################################
# Event Labeler
#   - Tool for labeling events
##########################################################################################
class EventLabeler(tk.Tk):
	def __init__(self, event_log_file, labeled_data_file, proofreading_mode=False):
		super().__init__()
		self.title("Event Labeler")
		self.proofreading_mode = proofreading_mode # Store proofreading mode flag

		if not self.proofreading_mode: # Normal labeling mode
			self._event_log_file = event_log_file # Get from argument
			self._labeled_data_file = labeled_data_file # Get from argument

			if not os.path.exists(self.event_log_file):
				messagebox.showerror("Error", f"Event log file not found: {self.event_log_file}")
				sys.exit()

			self._events = self.load_events()

		else: # Proofreading mode
			self._event_log_file = None
			self._labeled_data_file = labeled_data_file # Output filepath is still needed for proofreading mode to load from CSV
			self._events = []


		self._current_event_index = 0
		self._labeled_data = pd.DataFrame(columns=['description', 'noteworthiness'])

		self.load_labeled_data() # Load existing labeled data to avoid duplicates

		self._event_label_var = tk.StringVar()

		self._event_text_area = tk.Text(self, height=10, width=80, wrap=tk.WORD)
		self._event_text_area.pack(pady=10)
		self._event_text_area.config(state=tk.DISABLED) # Make read-only

		self._label_frame = ttk.LabelFrame(self, text="Noteworthiness")
		self._label_frame.pack(pady=10)

		for i in range(0, 6): # Labels 0-5
			radio_button = ttk.Radiobutton(self._label_frame, text=str(i), variable=self._event_label_var, value=str(i))
			radio_button.pack(side=tk.LEFT, padx=5)

		self._button_frame = ttk.Frame(self)
		self._button_frame.pack(pady=10)

		self._next_button = ttk.Button(self._button_frame, text="Next Event", command=self.next_event)
		self._next_button.pack(side=tk.LEFT, padx=5)

		self._save_button = ttk.Button(self._button_frame, text="Save Labeled Data", command=self.save_labeled_data_to_file)
		self._save_button.pack(side=tk.LEFT, padx=5)

		self._info_button = ttk.Button(self._button_frame, text="Open Info", command=self.open_noteworthiness_info)
		self._info_button.pack(side=tk.LEFT, padx=5)

		self.display_current_event()

	##########################################################################################
	# Load in log file
	##########################################################################################
	def load_events(self):
		try:
			with open(self._event_log_file, 'r') as f:
				lines = [re.sub(r'(?i)the user', "Twilli", line.strip()) for line in f if line.strip()]
				return lines
		except FileNotFoundError:
			messagebox.showerror("Error", f"Event log file not found: {self._event_log_file}")
			return []

	##########################################################################################
	# Load in csv file
	##########################################################################################
	def load_labeled_data(self):
		try:
			self._labeled_data = pd.read_csv(self._labeled_data_file)
				# Ensure descriptions are treated as strings for consistent comparison
			self._labeled_data['description'] = self._labeled_data['description'].astype(str)

		except FileNotFoundError:
			self._labeled_data = pd.DataFrame(columns=['description', 'noteworthiness']) # Initialize empty if file doesn't exis

	##########################################################################################
	# Shows current event
	##########################################################################################
	def display_current_event(self):
			# Proof reading mode
		if self.proofreading_mode:
			if self.current_event_index >= len(self.labeled_data):
				messagebox.showinfo("Info", "No more labeled events to proofread.")
				self.event_text_area.config(state=tk.NORMAL)
				self.event_text_area.delete("1.0", tk.END)
				self.event_text_area.insert(tk.END, "No more labeled events for proofreading.")
				self.event_text_area.config(state=tk.DISABLED)
				return

			event_data = self.labeled_data.iloc[self.current_event_index] # Get row as Series
			event_description = event_data['description']
			existing_label = str(event_data['noteworthiness']) # Get label from DataFrame, ensure string

			self.event_text_area.config(state=tk.NORMAL)
			self.event_text_area.delete("1.0", tk.END)
			self.event_text_area.insert(tk.END, event_description)
			self.event_text_area.config(state=tk.DISABLED)
			self.event_label_var.set(existing_label) # Set radio button to existing label
			
			# Not proofr4eading mode
		else:
			if self._current_event_index >= len(self._events):
				messagebox.showinfo("Info", "No more events to label.")
				self._event_text_area.config(state=tk.NORMAL)
				self._event_text_area.delete("1.0", tk.END)
				self._event_text_area.insert(tk.END, "No more events.")
				self._event_text_area.config(state=tk.DISABLED)
				return  # Exit if no more events

			event_description = self._events[self._current_event_index]

				# Check if this event is already labeled
			if (self._labeled_data['description'] == event_description).any():
				print(f"Skipping already labeled event (before label prompt): '{event_description}'")
				self._current_event_index += 1
				self.display_current_event()  # Recursively call to display the next event
				return  # Exit this call of display_current_event

				# If not already labeled, display it
			self._event_text_area.config(state=tk.NORMAL)
			self._event_text_area.delete("1.0", tk.END)
			self._event_text_area.insert(tk.END, event_description)
			self._event_text_area.config(state=tk.DISABLED)
			self._event_label_var.set("") # Clear radio button selection

	##########################################################################################
	# Open noteworthiness scale info
	##########################################################################################
	def open_noteworthiness_info(self):
		header_style_1 = ttk.Style()
		header_style_1.configure("BoldHeader1.TLabel", font=("TkDefaultFont", 12, "bold"))  # Corrected: .TLabel
		header_style_2 = ttk.Style()
		header_style_2.configure("BoldHeader2.TLabel", font=("TkDefaultFont", 10, "bold"))  # Corrected: .TLabel

		noteworthiness_info_window = tk.Toplevel(self)
		noteworthiness_info_window.title("Noteworthiness Scale")

		ttk.Label(noteworthiness_info_window, text="Noteworthiness Scale", style="BoldHeader1.TLabel").pack(padx=10, pady=10)
		
		ttk.Label(noteworthiness_info_window, text="0 - Malformed data - (Skip data)", style="BoldHeader2.TLabel").pack(padx=0, pady=2)
		scale_0_info = f"""
		The data is unusuable for some reason.
		We don't want it to be in the dataset, so ignore it.
		"""
		ttk.Label(noteworthiness_info_window, text=scale_0_info).pack(padx=10, pady=0)

		ttk.Label(noteworthiness_info_window, text="1 - Forgettable - (Literally nothing is happening)", style="BoldHeader2.TLabel").pack(padx=0, pady=2)
		scale_1_info = f"""
		Unchanging screens. 
		Desktop background the entire event.
		Sitting on the main menu.
		Watching idle animations.
		Yuto will never react to these events. Maybe if they keep reoccuring he'll say he's bored.
		These events will likely be filtered out of memory. 
		They may cause a seperate memory, e.g. (Yuto crying out of boredom)
		"""
		ttk.Label(noteworthiness_info_window, text=scale_1_info).pack(padx=10, pady=0)

		ttk.Label(noteworthiness_info_window, text="2 - Not noteworthy - (Happens all the time, and is boring)", style="BoldHeader2.TLabel").pack(padx=0, pady=2)
		scale_2_info = f"""
		Routine gameplay events. (e.g, navigating menus, running around in game)
		Scrolling through documentation, reading long walls of text.
		Typing code, writing out notes.
		Yuto will almost never react to these events.
		These events will likely be condensed and summarized to a very high level
		"""
		ttk.Label(noteworthiness_info_window, text=scale_2_info).pack(padx=10, pady=0)


		ttk.Label(noteworthiness_info_window, text="3 - Average - (Happens all the time, but it's not boring)", style="BoldHeader2.TLabel").pack(padx=0, pady=2)
		scale_3_info = f"""
		Normal gameplay events. (e.g, fighting mobs, looting)
		Opening up a new browser window or webpage

		Yuto will sometimes react to these events.
		These events will also likely be condensed and summarized.
		"""
		ttk.Label(noteworthiness_info_window, text=scale_3_info).pack(padx=10, pady=0)


		ttk.Label(noteworthiness_info_window, text="4 - Noteworthy - (Rare events)", style="BoldHeader2.TLabel").pack(padx=0, pady=2)
		scale_4_info = f"""
		Rare gameplay events. (e.g, beating a level, winning a boss fight, finding a rare item)
		Opening up a code editor (Yuto loves it when I start to work on features for him)
		Starting up a game (Yuto will likely comment if I start up a game)
		Yuto will usually react to these events
		These events will likely be stored into memory as is
		"""
		ttk.Label(noteworthiness_info_window, text=scale_4_info).pack(padx=10, pady=0)


		ttk.Label(noteworthiness_info_window, text="5 - Memorable - (Super rare events. High emotions)", style="BoldHeader2.TLabel").pack(padx=0, pady=2)
		scale_5_info = f"""
		Incredibly rare gameplay events, or ones that illicit high emotions. 
		(e.g, finding a mythic, dying on a hardcore character)
		High emotional events. (e.g, getting a crazy DM, crying, laughing really hard)
		Yuto will always react to these events
		These events will always be stored into memory as is
		"""
		ttk.Label(noteworthiness_info_window, text=scale_5_info).pack(padx=10, pady=0)

	##########################################################################################
	# Next Event
	#   - Gets next unlabeled data
	##########################################################################################
	def next_event(self):
		label = self._event_label_var.get()
		if not label:
			messagebox.showwarning("Warning", "Please select a noteworthiness label.")
			return

		if self.proofreading_mode:
			# Update existing label in DataFrame
			self.labeled_data.at[self.current_event_index, 'noteworthiness'] = int(label)
		else:
			# Add new labeled event
			event_description = self.events[self.current_event_index]
			new_row = pd.DataFrame([{'description': event_description, 'noteworthiness': int(label)}])
			self.labeled_data = pd.concat([self.labeled_data, new_row], ignore_index=True)

		self.current_event_index += 1
		self.display_current_event()

	##########################################################################################
	# Save data
	##########################################################################################
	def save_labeled_data_to_file(self):
		self._labeled_data.to_csv(self._labeled_data_file, index=False)
		messagebox.showinfo("Info", f"Labeled data saved to {self._labeled_data_file}")

##########################################################################################
# Main
##########################################################################################
if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Event Labeler with Proofreading Mode")
	parser.add_argument("--log_filepath", "-l", type=str, help="Path to the log file containing events", required=False) # Made optional for proofreading mode
	parser.add_argument("--output_filepath", "-o", type=str, help="Path to the output csv file where we store the labeled data", required=False) # Made optional for proofreading mode
	parser.add_argument("--proofread", action="store_true", help="Enable proofreading mode to review existing labels")
	args = parser.parse_args()

	if not args.proofread: # Check if NOT in proofreading mode
		if not args.log_filepath or not args.output_filepath: # Manually check if required args are missing
			parser.error("--log_filepath and --output_filepath are required unless --proofread is enabled.") # Use parser.error to show error message and exit

		app = EventLabeler(log_filepath=args.log_filepath, output_filepath=args.output_filepath, proofreading_mode=args.proofread) # Pass arguments
	else: # Proofreading mode
		if not args.output_filepath: # output_filepath is still required for proofreading mode
			parser.error("--output_filepath is required even in proofreading mode to load labeled data.")
		app = EventLabeler(log_filepath=None, output_filepath=args.output_filepath, proofreading_mode=args.proofread) # Pass arguments

	app = EventLabeler(event_log_file=args.log_filepath, labeled_data_file=args.output_filepath)
	app.mainloop()