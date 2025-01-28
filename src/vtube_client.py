##### [TODO]
# Figure out error handling for all the async stuff, cause it'll cause issues if
# tasks fail while the event loop moves on
#########################################################################################
import asyncio
import websockets
import json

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

    ##########################################################################################
    # Closes websocket. Wrapped in async function so we can call asyncio create_task on it
    ##########################################################################################
    async def close_web_socket(self):
        if self._web_socket:
            await self._web_socket.close()

    ##########################################################################################
    # Creates a websocket and connects to VTube Studio
    ##########################################################################################
    async def authenticate_and_connect(self):
        if self._web_socket: # If we're already connected, no need to do it again
            return

        self._web_socket = await websockets.connect(self._uri)

        # json.dumps() turns a python dictionary into a json string
        # json.loads turns a json string into a python dictionary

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
        await self._web_socket.send(json.dumps(auth_request))

            # Receive the response
        auth_response = await self._web_socket.recv()
        auth_data = json.loads(auth_response)

            # Get the auth token from the response
        self._auth_token = auth_data.get("data").get("authenticationToken")

            # Send a connection request using the token        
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
        await self._web_socket.send(json.dumps(connect_request))

            # Receive the response
        connect_response = await self._web_socket.recv()
        print(json.loads(connect_response))


##########################################################################################
# Main test driver
##########################################################################################
async def main():
    URI = "ws://localhost:8001" # Default VTube Studio WebSocket address
    vtube_client = VTubeClient(URI)
    await vtube_client.authenticate_and_connect()
    await vtube_client.close_web_socket()

##### [NOTE]
# Runs this code if we start the program from this file
##########################################################################################
if __name__ == "__main__":
    asyncio.run(main())

##########################################################################################
# Keeping old code for reference, since im not using source control right now

#### OLD CODE ####
##################
'''
class VTubeClient:
    def __init__(self, uri):
        self._uri = uri
        self._web_socket = None
        self._auth_token = None

        asyncio.run(self.authenticate_and_connect())

    ##### [NOTE]
    # We can't use asyncio.run() to close the websocket because asyncio.run() creates a new
    # event loop during the normal event loop, which will end once there are no more tasks 
    # and the object is cleaned up. We cant have a new event loop running when the parent 
    # event loop ends, so we have to use asyncio.create_task() to create a task that will be
    # executed on the currently running event loop, ensuring the task gets completed
    # before the event loop ends.
    #   See:
    #     https://medium.com/dev-bits/a-minimalistic-guide-for-understanding-asyncio-in-python-52c436c244ea
    ##########################################################################################
    def __del__(self):
        if self._web_socket:
            asyncio.create_task(self.close_web_socket())

    ##########################################################################################
    # Closes websocket. Wrapped in async function so we can call asyncio create_task on it
    ##########################################################################################
    async def close_web_socket(self):
        if self._web_socket:
            await self._web_socket.close()

    ##########################################################################################
    # Creates a websocket and connects to VTube Studio
    ##########################################################################################
    async def authenticate_and_connect(self):
        if self._web_socket: # If we're already connected, no need to do it again
            return

        self._web_socket = await websockets.connect(URI)

        # json.dumps() turns a python dictionary into a json string
        # json.loads turns a json string into a python dictionary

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
        await self._web_socket.send(json.dumps(auth_request))

            # Receive the response
        auth_response = await self._web_socket.recv()
        auth_data = json.loads(auth_response)

            # Get the auth token from the response
        self._auth_token = auth_data.get("data").get("authenticationToken")

            # Send a connection request using the token        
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
        await self._web_socket.send(json.dumps(connect_request))

            # Receive the response
        connect_response = await self._web_socket.recv()
        print(json.loads(connect_response))


##### [NOTE]
# Runs this code if we start the program from this file
##########################################################################################
if __name__ == "__main__":
    URI = "ws://localhost:8001" # Default VTube Studio WebSocket address
    vtube_client = VTubeClient(URI)
'''
##########################################################################################

#### OLD TEST CODE ####
#######################
'''

##### [NOTE]
# 'async with' creates a context manager that automatically closes the websocket despite 
#  how we exit the context
#
# For Example:
#   with ThreadPool() as pool
# -- is the same as --
#   pool = ThreadPool()
#       try:
#           ...
#       finally:
#           pool.close()
#
# it's syntatic sugar for the try... finally block, that ensures the resource is closed.
# cool python thing i guess lol, kinda like creating a scope and having objects fall out 
# of it in c++
##########################################################################################
async def authenticate_and_connect():
    URI = "ws://localhost:8001" # Default VTube Studio WebSocket address

    async with websockets.connect(URI) as websocket:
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
        await self._websocket.send(json.dumps(auth_request))

            # Receive the response
        auth_response = await websocket.recv()
        auth_data = json.loads(auth_response)

            # Get the auth token from the response
        auth_token = auth_data.get("data").get("authenticationToken")

            # Send a connection request using the token        
        connect_request = {
            "apiName": "VTubeStudioPublicAPI",
            "apiVersion": "1.0",
            "messageType": "AuthenticationRequest",
            "data": {
                "pluginName": "yuto-kun-gpt",
                "pluginDeveloper": "twilli",
                "authenticationToken": auth_token
            }
        }
        await websocket.send(json.dumps(connect_request))

            # Receive the response
        connect_response = await websocket.recv()
            print(json.loads(connect_response))

if __name__ == "__main__": 
    asyncio.run(authenticate_and_connect())

'''