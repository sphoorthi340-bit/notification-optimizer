"""
server/app.py - Official OpenEnv Server Wrapper
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openenv.core.env_server import create_app
from server.my_environment import NotificationEnvironment
from models import NotificationAction, NotificationObservation

app = create_app(NotificationEnvironment, NotificationAction, NotificationObservation)

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()