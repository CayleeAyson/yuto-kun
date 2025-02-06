##########################################################################################
# ContextAwarenessEngine
#  - Takes in input data from other modules and decides when Yuto should respond
#  - Keeps a running history of all the input data.
##########################################################################################
class ContextAwarenessEngine:
    def __init__(self):
        self.context_history = [] # List to store context events in order

    def process_input(self, source, data_content, timestamp, data_type="event", metadata=None):

        standardized_data = {
            "source": source,
            "type": data_type,
            "timestamp": timestamp,
            "content": data_content,
            "metadata": metadata if metadata else {}
        }

        self.context_history.append(standardized_data) # Store in context history for now

        # Basic routing based on source and type (expand later)
        if source == "speech_to_text":
            self._process_speech_input(standardized_data)
        elif source == "screen_capture":
            self._process_screen_input(standardized_data)
        # ... add routing for other sources later

        self.trigger_response_check() # Check if Yuto-kun should respond

    def _process_speech_input(self, data):
        # Basic processing for speech input (e.g., log it for now)
        print(f"Processed speech input: {data['content']}")

    def _process_screen_input(self, data):
        # Basic processing for screen input (e.g., log it for now)
        print(f"Processed screen input: {data['content']}")

    def trigger_response_check(self):
        # Basic trigger logic for now (e.g., respond if speech input detected recently)
        if self.context_history and self.context_history[-1]["source"] == "speech_to_text":
            print("Response triggered (basic logic - speech detected)")
            self.generate_yuto_response()  # Call your GPT-4 response generation function

    def generate_yuto_response(self):
        # Placeholder - Call your GPT-4 function here, passing context
        print("Generating Yuto-kun response (using GPT-4 placeholder)")
        # ... Integrate with your GPT-4 response generation logic ...
        # ... Pass relevant context from self.context_history to GPT-4 ...


# Example Usage:
cae = ContextAwarenessEngine()

# Simulate input from modules
cae.process_input(source="speech_to_text", data_content="Hello Yuto-kun!", data_type="message", metadata={"intent": "direct_address"})
cae.process_input(source="screen_capture", data_content="Player Level Up!", data_type="game_event", metadata={"note_worthiness": "high"})