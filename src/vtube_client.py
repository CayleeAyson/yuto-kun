##### [TODO]
# Figure out error handling for all the async stuff, cause it'll cause issues if
# tasks fail while the event loop moves on
#########################################################################################
import asyncio
import websockets
import json
from enum import Enum
import helpers
from PIL import Image, ImageDraw, ImageFont
import io
import base64
##########################################################################################
# VTube Studio API:
#   https://github.com/DenchiSoft/VTubeStudio?tab=readme-ov-file#event-api
##########################################################################################

##### [NOTE]
# There are no private methods in python, but apparently it's convention to prefix
# the name with an underscore to indicate that it's intended to be private
##########################################################################################

##########################################################################################
# VTube Studio Client
#  - Manages the websocket for VTube Studio
#  - Handles VTuber animations
##########################################################################################
class VTubeClient:
	def __init__(self, uri):
		self._uri = uri
		self._web_socket = None
		self._auth_token = None
		self._current_expression = None

		self._current_subtitle_gif = None
		self._frame_timings = None
		
		self._logger = helpers.init_logger(__name__, self.__class__.__name__)

	# Define expression states here:
	##########################################################################################
	"""
		self._expression_states = {
			"neutral": 
		}
	"""

	##########################################################################################
	# Creates a websocket and connects to VTube Studio
	##########################################################################################
	@helpers.log_start
	async def authenticate_and_connect(self):
		self._logger.info("Connecting to websocket...")
		try:
			self._web_socket = await websockets.connect(self._uri)
		except Exception as e:
			self._logger.critical(f"Error while connecting to websocket: {e}")
			raise
		self._logger.info("Connected to websocket successfully")
		
		self._logger.info("Awaiting auth token...")
			# Request auth token
		auth_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "AuthenticationTokenRequest",
			"data": {
				"pluginName": "yuto-kun-gpt",
				"pluginDeveloper": "twilli"
			}
		}
		try:
			await self._web_socket.send(json.dumps(auth_request))
		except Exception as e:
			self._logger.critical(f"Error while sending auth request to websocket: {e}")
			raise

			# Receive the auth token
		auth_response = await self._web_socket.recv()
		auth_data = json.loads(auth_response)
		self._logger.info("Received auth token!")

			# Get the auth token from the response
		self._auth_token = auth_data.get("data").get("authenticationToken")

			# Send a connection request using the token        
		self._logger.info(f"Sending connection request with auth token...")
		connect_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "AuthenticationRequest",
			"data": {
				"pluginName": "yuto-kun-gpt",
				"pluginDeveloper": "twilli",
				"authenticationToken": self._auth_token
			}
		}
		try:
			await self._web_socket.send(json.dumps(connect_request))
		except Exception as e:
			self._logger.critical(f"Error while sending connection request: {e}")
			raise

			# Receive the response
		connect_response = await self._web_socket.recv()
		self._logger.debug(json.loads(connect_response))
		self._logger.info(f"Connection request accepted!")

			# Request permission to load custom images
		self._logger.info(f"Requesting permission to load custom images...")
		request_permission = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"requestID": "SomeID",
			"messageType": "PermissionRequest",
			"data": {
				"requestedPermission": "LoadCustomImagesAsItems"
			}
		}

		await self._web_socket.send(json.dumps(request_permission))
		permission_response = await self._web_socket.recv()
		self._logger.debug(json.loads(permission_response))
		self._logger.info(f"Connection request accepted!")

	##########################################################################################
	# Closes websocket.
	##########################################################################################
	@helpers.log_stop
	async def close_web_socket(self):
		self._logger.info("Closing websocket...")

		if self._web_socket:
			await self._web_socket.close()
			self._web_socket = None
			self._logger.info("Websocket closed!")
		else:
			self._logger.info("No websocket to close!")

	##########################################################################################
	# Get all expression states
	##########################################################################################
	async def get_all_expression_states(self):
		request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"messageType": "ExpressionStateRequest",
			"data": {
				"details": True
			}
		}
		await self._web_socket.send(json.dumps(request))
		
		response = await self._web_socket.recv()
		print(json.loads(response))


	##########################################################################################
	# Display subtitles
	##########################################################################################
	async def display_subtitles(self, frames):
		subtitle_gif = self.create_subtitles(frames)

		load_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"requestID": "SomeID",
			"messageType": "ItemLoadRequest",
			"data": {
				"fileName": "subtitles.gif",
				"positionX": 0,
				"positionY": 0,
				"size": 0.55,
				"rotation": 0,
				"fadeTime": 0,
				"order": 4,
				"failIfOrderTaken": False,
				"smoothing": 0,
				"censored": False,
				"flipped": False,
				"locked": False,
				"unloadWhenPluginDisconnects": True,
				"customDataBase64": subtitle_gif,
				"customDataAskUserFirst": False,
				"customDataSkipAskingUserIfWhitelisted": True,
				"customDataAskTimer": -1,
			}
		}

		await self._web_socket.send(json.dumps(load_request))
		load_response = await self._web_socket.recv()
		response = json.loads(load_response)
		print(response)

		for frame in frames:
			print(frame)

		item_id = response.get("data").get("instanceID")
		print(f"Item ID: {item_id}")

			# Play the subtitles
		tasks = [self.play_frame(item_id, idx) for idx in range(len(frames))]
		await asyncio.gather(*tasks)

		await asyncio.sleep(2.0)
		unload_request ={
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"requestID": "SomeID",
			"messageType": "ItemUnloadRequest",
				"data": {
					"unloadAllInScene": False,
					"unloadAllLoadedByThisPlugin": True,
					"allowUnloadingItemsLoadedByUserOrOtherPlugins": True
				}
		}
		unload_response = await self._web_socket.send(json.dumps(unload_request))
		print(unload_response)

	async def play_frame(self, item_id, frame_idx):
		await asyncio.sleep(self._frame_timings[frame_idx])

		play_frame_request = {
			"apiName": "VTubeStudioPublicAPI",
			"apiVersion": "1.0",
			"requestID": "SomeID",
			"messageType": "ItemAnimationControlRequest",
			"data": {
				"itemInstanceID": item_id,
				"framerate": 1,
				"frame": frame_idx,
				"brightness": 1,
				"opacity": 1,
				"setAutoStopFrames": False,
				"setAnimationPlayState": False,
				"animationPlayState": False
			}
		}
		await self._web_socket.send(json.dumps(play_frame_request))
		play_frame_response = await self._web_socket.recv()
		print(json.loads(play_frame_response))
	##########################################################################################
	# Create subtitles
	##########################################################################################
	def create_subtitles(self, frames):
		rendered_frames = []
		self._frame_timings = []

		for frame in frames:
			image = Image.new("RGBA", (800, 500), (0, 0, 0, 0))
			draw = ImageDraw.Draw(image)
			font = ImageFont.truetype("./res/Atma/Atma-Regular.ttf", 20)
			bbox = draw.textbbox((0, 0), frame["text"], font=font)
			text_width = bbox[2] - bbox[0]
			text_height = bbox[3] - bbox[1]
			x = (800 - text_width) / 2
			y = (500 - text_height) / 2

				# Draw the text with outline
			draw.text(
				(x, y),
				frame["text"],
				font=font,
				fill="white",
				stroke_width=1,
				stroke_fill="black" 
			)

			rendered_frames.append(image)
			self._frame_timings.append(frame["wait_time"])
		
		output_buffer = io.BytesIO()
		rendered_frames[0].save(
			output_buffer,
			format='GIF',
			save_all=True,
			append_images=rendered_frames[1:],
			duration=100,
			loop=0
		)

		gif_bytes = output_buffer.getvalue()
		output_buffer.close() 
	
		base64_gif = base64.b64encode(gif_bytes).decode('utf-8')  # Encode to base64 and decode to string

		return base64_gif
	
##########################################################################################
# Main test driver
##########################################################################################
async def main():
	URI = "ws://localhost:8001" # Default VTube Studio WebSocket address
	vtube_client = VTubeClient(URI)
	await vtube_client.authenticate_and_connect()

	frames = [ {"text": "Hello", "wait_time": 1}, {"text": "Hello world", "wait_time": 1} ]
		
	await vtube_client.create_subtitles("hello world")
	await asyncio.sleep(10)
	await vtube_client.close_web_socket()

##### [NOTE]
# Runs this code if we start the program from this file
##########################################################################################
if __name__ == "__main__":
	asyncio.run(main())