# SF Parking Mobile App (Expo / React Native)

Mobile client for SF Parking Intelligence: live GPS-centered parking space predictions and GasBuddy-style spot reporting with points and peer confirmations.

## Quickstart

1. Start the backend API from the repository root:

```bash
python3 scripts/serve_api.py --host 0.0.0.0 --port 8000
```

2. Run the Expo app:

```bash
cd mobile
npm install
EXPO_PUBLIC_SF_PARKING_API_URL=http://<your-lan-ip>:8000 npx expo start
```
