import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd


##########################################################################################
# Event Labeler
#   - Tool for labeling events
##########################################################################################
class EventLabeler(tk.Tk):
	def __init__(self, event_log_file="training_data/events/gaming/events_gaming_league.log", labeled_data_file="training_data/labeled_events.csv"):
		super().__init__()
		self.title("Event Labeler")
		self.event_log_file = event_log_file
		self.labeled_data_file = labeled_data_file
		self.events = self.load_events()
		self.current_event_index = 0
		self.labeled_data = pd.DataFrame(columns=['description', 'noteworthiness'])
		self.load_labeled_data() # Load existing labeled data to avoid duplicates

		self.event_label_var = tk.StringVar()

		self.event_text_area = tk.Text(self, height=5, width=60, wrap=tk.WORD)
		self.event_text_area.pack(pady=10)
		self.event_text_area.config(state=tk.DISABLED) # Make read-only

		self.label_frame = ttk.LabelFrame(self, text="Noteworthiness")
		self.label_frame.pack(pady=10)

		for i in range(1, 6): # Labels 1-5
			radio_button = ttk.Radiobutton(self.label_frame, text=str(i), variable=self.event_label_var, value=str(i))
			radio_button.pack(side=tk.LEFT, padx=5)

		self.button_frame = ttk.Frame(self)
		self.button_frame.pack(pady=10)

		self.next_button = ttk.Button(self.button_frame, text="Next Event", command=self.next_event)
		self.next_button.pack(side=tk.LEFT, padx=5)

		self.save_button = ttk.Button(self.button_frame, text="Save Labeled Data", command=self.save_labeled_data_to_file)
		self.save_button.pack(side=tk.LEFT, padx=5)

		self.display_current_event()

	##########################################################################################
	# Load in log file
	##########################################################################################
	def load_events(self):
		try:
			with open(self.event_log_file, 'r') as f:
				return [line.strip() for line in f if line.strip()] # Read non-empty lines
		except FileNotFoundError:
			messagebox.showerror("Error", f"Event log file not found: {self.event_log_file}")
			return []

	##########################################################################################
	# Load in csv file
	##########################################################################################
	def load_labeled_data(self):
		try:
			self.labeled_data = pd.read_csv(self.labeled_data_file)
			# Ensure descriptions are treated as strings for consistent comparison
			self.labeled_data['description'] = self.labeled_data['description'].astype(str)
		except FileNotFoundError:
			self.labeled_data = pd.DataFrame(columns=['description', 'noteworthiness']) # Initialize empty if file doesn't exis

	##########################################################################################
	# Shows current event
	##########################################################################################
	def display_current_event(self):
		if self.current_event_index >= len(self.events):
			messagebox.showinfo("Info", "No more events to label.")
			self.event_text_area.config(state=tk.NORMAL)
			self.event_text_area.delete("1.0", tk.END)
			self.event_text_area.insert(tk.END, "No more events.")
			self.event_text_area.config(state=tk.DISABLED)
			return  # Exit if no more events

		event_description = self.events[self.current_event_index]

		# Check if this event is already labeled
		if (self.labeled_data['description'] == event_description).any():
			print(f"Skipping already labeled event (before label prompt): '{event_description}'")
			self.current_event_index += 1
			self.display_current_event()  # Recursively call to display the next event
			return  # Exit this call of display_current_event

		# If not already labeled, display it
		self.event_text_area.config(state=tk.NORMAL)
		self.event_text_area.delete("1.0", tk.END)
		self.event_text_area.insert(tk.END, event_description)
		self.event_text_area.config(state=tk.DISABLED)
		self.event_label_var.set("") # Clear radio button selection

	##########################################################################################
	# Next Event
	#   - Gets next unlabeled data
	##########################################################################################
	def next_event(self):
		label = self.event_label_var.get()
		if not label:
			messagebox.showwarning("Warning", "Please select a noteworthiness label.")
			return

		event_description = self.events[self.current_event_index]
		new_row = pd.DataFrame([{'description': event_description, 'noteworthiness': int(label)}])
		self.labeled_data = pd.concat([self.labeled_data, new_row], ignore_index=True)

		self.current_event_index += 1
		self.display_current_event() # Call display_current_event to show the next (potentially unlabeled) event


	##########################################################################################
	# Save data
	##########################################################################################
	def save_labeled_data_to_file(self):
		self.labeled_data.to_csv(self.labeled_data_file, index=False)
		messagebox.showinfo("Info", f"Labeled data saved to {self.labeled_data_file}")

if __name__ == "__main__":
	app = EventLabeler()
	app.mainloop()