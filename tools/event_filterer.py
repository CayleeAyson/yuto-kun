import os
import re
import textwrap
import datetime

import argparse

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

##########################################################################################
# Event Filterer
#   - Filters out already collected events
##########################################################################################
class EventFilterer:
	def __init__(self, 
				 log_filepath,
				 output_filepath = None,
				 filtered_log_filepath=None, 
				 collected_log_filepath=None):

		self._log_filepath = log_filepath                     # Filepath that contains events
		self._output_filepath = output_filepath				  # Output filepath to put filtered events into
		self._filtered_log_filepath = filtered_log_filepath   # Filepath to log the filtered out events in a human-readable form
		self._collected_log_filepath = collected_log_filepath # Filepath to log the collected events in a human-readable form

		self._sbert_model = None # Model for sentence embeddings to check for similarity

			# File handle for filtered events
		self._output_log = None

			# File handles for the collected/filtered event logs.
			# Human-readable logs with debugging/meta info, such as similarity scores.
		self._filtered_events_log = None 
		self._collected_events_log = None

			# The list of moment descriptions, including sentence embeddings.
			# This is a list of dictionary objects.
		self._event_list = list()
		self._output_event_list = list()
		
	##########################################################################################
	# Starts resources
	##########################################################################################
	def start(self):
		self._sbert_model = SentenceTransformer('all-mpnet-base-v2') 
		
			# Check if our event log exists
		if not os.path.exists(self._log_filepath): 
			print(f"Error: Input log file {self._log_filepath} does not exist")
			exit(-1)

			# Embed every event
		num_events_embeded = 0
		print("Embedding input events...")
		with open(self._log_filepath, "r") as events_log:
			events_log.seek(0)
			for line in events_log:
				line = line.strip()
				if line:
					new_embedding = self._sbert_model.encode(line)
					self._event_list.append({"description": line, "embedding": new_embedding})
					num_events_embeded += 1
					print(f"Num events embeded: {num_events_embeded}", end='\r', flush=True)
		print("\n")

			# Check if the output file exist. Create the directory if it doesnt exist.
		if not os.path.exists(self._output_filepath):
			print(f"Output log filepath '{self._output_filepath}' does not exist. Creating it now...")
			output_log_dir = os.path.dirname(self._output_filepath)
			os.makedirs(output_log_dir, exist_ok=True)

		self._output_log = open(self._output_filepath, "a")

			# If we supplied a filepath, check if the collected log file exists. Create the directory if it doesnt exist.
		if self._collected_log_filepath is not None:
			if not os.path.exists(self._collected_log_filepath):
				print(f"Collected log filepath '{self._collected_log_filepath}' does not exist. Creating it now...")
				collected_log_dir = os.path.dirname(self._collected_log_filepath)
				os.makedirs(collected_log_dir, exist_ok=True)

				# Open the log for collected events for writing. Creates file if it doesn't exist.
			self._collected_events_log = open(self._collected_log_filepath, "a")

			# If we supplied a filepath, check if the filtered log file exists. Create the directory if it doesnt exist.
		if self._filtered_log_filepath is not None:
			if not os.path.exists(self._filtered_log_filepath):
				print(f"Filtered log filepath '{self._filtered_log_filepath}' does not exist. Creating it now...")
				filtered_log_dir = os.path.dirname(self._filtered_log_filepath)
				os.makedirs(filtered_log_dir, exist_ok=True)

				# Open the log for filtered events for writing. Creates file if it doesn't exist.
			self._filtered_events_log = open(self._filtered_log_filepath, "a")

	##########################################################################################
	# Filters all the events
	##########################################################################################
	def run(self):
			# Add the first event
		self._output_log.write(self._event_list[0]["description"])
		self._output_event_list.append(self._event_list[0])

		print("Filtering events...")
		num_events_checked = 1
		num_events_collected = 1

		for event in self._event_list:
			is_similar, most_similar_event, similarity_score = self._is_event_too_similar(event, 0.7)

				# Put each sentence into a new line for human readability
			description_with_new_lines = event["description"]
			description_with_new_lines = re.sub(r'(?<=[.!?])\s+', '\n', description_with_new_lines)
			description_with_new_lines = textwrap.dedent(description_with_new_lines)

			similiar_event_description = most_similar_event["description"]
			similiar_event_description = re.sub(r'(?<=[.!?])\s+', '\n', similiar_event_description)
			similiar_event_description = textwrap.dedent(similiar_event_description)

				# Create the human-readable string to log.
			log_string = textwrap.dedent(f"""\
[ * Event compared * ] -
{description_with_new_lines}

[ * Highest scoring event * ] -
{similiar_event_description}

	- Similarity Score: {similarity_score}
*********************************************************************************************************

""")

				# If the new event isn't too similar to any of our already recorded ones:
			if is_similar is False:
					# Record event in our unformatted event list that we plan to label
				self._output_log.write(f"{event['description']}\n")

					# Append to our output list
				self._output_event_list.append(event)

					# Log collected event in human-readable log
				self._collected_events_log.write(log_string)
				num_events_collected += 1

				# IF the new event is too similar to any of our already recorded ones:
			else:
					# Log filtered event in human-readable log
				self._filtered_events_log.write(log_string)

			num_events_checked += 1

			print(f"Num events_checked: {num_events_checked}\tNum events_collected: {num_events_collected}", end='\r', flush=True)

		print("\n")
		print("Finished filtering!")

	##########################################################################################
	# Stops
	##########################################################################################
	def stop(self):
		if self._output_log:
			self._output_log.close()
		if self._filtered_events_log:
			self._filtered_events_log.close()
		if self._collected_events_log:
			self._collected_events_log.close()

	##########################################################################################
	# Gets the timestamp
	##########################################################################################
	def _get_timestamp(self):
		time_stamp = datetime.datetime.now()
		time_stamp_string = time_stamp.astimezone(datetime.timezone.utc).isoformat()
		return time_stamp_string

	##########################################################################################
	# Test if an event is too similar to any of our stored events
	# Returns:
	#  1. Whether or not the event is similar
	#  2. The first similar event to be found (If the event is too similar, 
	#     otherwise returns the event with the highest similarity score. None if there is nothing to compare to)
	#  3 The similarity score (If the event is too similar, 
	##########################################################################################
	def _is_event_too_similar(self, new_event, threshold):
		most_similar_event = None
		highest_similarity_score = 0.0

			# Compare event to our already filtered list
		for event in self._output_event_list:
			new_embedding = new_event["embedding"]
			embedding_to_compare = event["embedding"]
			similarity_score = cosine_similarity([embedding_to_compare], [new_embedding])[0][0] # Cosine Similarity

			if highest_similarity_score < similarity_score:
				most_similar_event = event
				highest_similarity_score = similarity_score

				 # Filter out (too similar)
			if similarity_score >= threshold:
				return True, event, similarity_score

			 # Keep (not too similar)
		return False, most_similar_event, highest_similarity_score

##########################################################################################
# Main
##########################################################################################
def main():
	program_description = f"""
	Takes in an event log and filters out similar events

	Arguments:
		--log_filepath (-l): Path to the log file.
		--output_filepath (-o): Path to the output logfile where we store filtered events.
		--collected_log_filepath (-cl): Path to the collected human-readable log file. Won't log if no filepath is provided.
		--filtered_log_filepath (-fl): Path to the filtered human-readable log file. Won't log if no filepath is provided.
	"""
	parser = argparse.ArgumentParser(description=program_description)

		# Parse the arguments
	parser.add_argument("--log_filepath", "-l", type=str, help="Path to the log file containing events", required=True)
	parser.add_argument("--output_filepath", "-o", type=str, help="Path to the output logfile where we store filtered events", required=True)

	parser.add_argument("--collected_log_filepath", "-cl", type=str, default=None, 
					 help="Path to the collected log human-readable file. Won't log if no filepath is provided.", required=False)
	
	parser.add_argument("--filtered_log_filepath", "-fl", type=str, default=None, 
					 help="Path to the filtered human-readable log file. Won't log if no filepath is provided.", required=False)
	

	args = parser.parse_args()

	print("Starting event filterer...")
	print("Event log:", args.log_filepath)
	print("Output log:", args.output_filepath)
	print("Logging collected events to:", args.collected_log_filepath)
	print("Logging filtered events to:", args.filtered_log_filepath)

	print("\n")

	event_filterer = EventFilterer(
		log_filepath=args.log_filepath,
		output_filepath=args.output_filepath,
		filtered_log_filepath=args.filtered_log_filepath,
		collected_log_filepath=args.collected_log_filepath,
	)

	try:
		print("Press Ctrl+C to exit.")
		event_filterer.start()
		event_filterer.run()

	except KeyboardInterrupt:
		print("\nKeyboard interrupt received. Exiting...")
	except Exception as e:
		print(f"Error: {e}")

	finally:
		event_filterer.stop()
		print("Closing application...")

if __name__ == "__main__":
	main()