# Studio Character Voice Bank (`assets/voices/`)

Place clean 3–8 second dry studio `.mp3` or `.wav` reference clips here to lock character vocal timbre across shots and episodes via **Doubao-Seed-TTS-3.0** (`references=[{"audio_data": ...}]`):

- **By Role Archetype**: `shonen_protagonist.mp3`, `scarred_mentor.mp3`, `abyssal_antagonist.mp3`, `fierce_heroine.mp3`, `scholar_mage.mp3`, `narrator_epic.mp3`
- **By Character Name / Explicit `voice_id`**: e.g. `史蒂夫.wav`, `老猎人.wav`, `custom_boss.mp3`

When no local anchor file is present for an archetype, `CharacterVoiceBank` (`backend/audio_v2/voice_bank.py`) automatically binds the official `Doubao-Seed-TTS-3.0` (`*_uranus_bigtts`) dramatic voice cast.
