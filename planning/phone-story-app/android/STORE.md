# The Google Play page, draft of December 26, 2026

Storyster was added to Play Console on December 26, 2026 (free app, com.jbrick2070.storyster). Saved there: the listing with all eight pictures labeled as made with AI, the category, and every app content form, the content rating included. Version 1.0 (1), signed from commit 2dab5c79, was sent to Google on December 26, 2026 and approved the same day. Version 1.0 (2), with layouts for foldable phones, signed from commit f6431bf7, was sent for review that evening as an update of the same closed test. Its native debug symbols were added the same evening. Only `libonnxruntime4j_jni.so` still carries names: Google and Microsoft strip the other libraries and publish no symbols for them. `release.sh` makes this file for each version. The closed test is live for the testers group. Testers Community got the join link that evening (Pro plan, 25 testers, day 0 of 16). Keep the test running: Google wants 12 testers for 14 days in a row. Version 1.0 (3), with Shakespeare, was sent for review as an update of the same closed test on December 27, 2026. It went live there the same day. Version 1.0 (4), with the content filter, signed from commit 4afeeaa4, was sent for review as the next update on December 29, 2026. It went live there the same day. Nothing is public.

## Words

- **Icon:** the purple radio Jeffrey chose on December 26, 2026. `store/icon.swift` makes the icons of both apps, `icon.png`, `feature.jpg` and the App Store header from `store/icon-art.webp`. The iPhone app has it from build 1.0 (3).
- **Name (30 letters at most):** Storyster
- **Short description (80):** Type an idea. Get a radio play with a cast, music and pictures.
- **Category:** Entertainment. **Price:** free, no ads, no purchases.
- **Contact:** jbrick2070@gmail.com. **Site:** https://jbrick2070.github.io/ComfyUI-OldTimeRadio/
- **Privacy policy:** https://jbrick2070.github.io/ComfyUI-OldTimeRadio/storyster/privacy.html

**Full description (4000)**

> Storyster is a little radio studio in your pocket. Type an idea, pick today's news, or open a classic. The app casts the voices, plays every part, adds the sound effects and the music, and puts the cast on screen.
>
> Everything is made on your phone. No account, no ads, no tracking. Apart from the news, extra downloads and reports you send, it all works in airplane mode.
>
> MAKE
> • Radio dramas with a full cast, sound effects and music
> • Your own idea, a surprise, a classic, science news, or film and radio history
> • Your own script, performed word for word
> • Every show has moving pictures: a shadow theater, or a pixel stage
>
> KEEP AND SHARE
> • Movies in wide, tall or square, with captions
> • The sound, the script and a captions file
>
> REAL MODELS, REAL NAMES
> • See which AI does each job, how big it is, who made it and under which license
>
> Classics and your own scripts work right away. New stories need one extra download, Gemma 4 E2B, 2.6 GB, and a phone with 8 GB of memory.
> What the AI writes and draws is made up. It can be wrong, and it can be strange. You can report anything it should not have made, right in the app. For adults.

## Paragraph to add to the privacy page

> Android: if you send a report about something the AI made, we receive what the report page shows you before you send it: the reason, your words, the app version, the names of the AI models, and the show's title and script if you leave them in. It also says which page you sent it from and, if the safety filter had just stopped something, the message it showed you. It comes to us through Google Forms. Reports are used only to fix the app. To have one deleted, write to jbrick2070@gmail.com.

## Data Safety answers

- Collected: "Other user-generated content", only when the person sends a report. Optional. For app functionality. Encrypted on the way. Can be deleted on request.
- Shared: no. Tracking, location, contacts, identifiers: none.

## Other forms

- Content rating questionnaire, done December 26, 2026: violence, fear, sexual references, strong language, alcohol, tobacco and drug mentions yes. The answers are from before the content filter, and they still hold: mystery, fear, swearing, romance and drinks can come up. Nothing of it is the app's main purpose, and none is shown in pictures. It gave Mature 17+ in North America, 14 in Brazil, 12 in Germany and Parental guidance in Europe. Target age: 18 and over.
- AI-generated content: yes. Reporting is inside the app, on every show, script and story page, and on the About page.
- Ads: no. News app: no. Health: no. Government: no. Sign-in: none needed.
- No foreground service, and no permissions beyond the internet and network state.

## Two risks to settle before sending it

1. Google asks for reporting "without needing to exit the app". Done: reports go to a Google Form from inside the app.
2. Google does not allow sexual content made to gratify, at any age rating, and holds the developer responsible for what an AI app makes. Done in 1.0 (4): the same content filter as on iPhone, see `PLAN.md`.

## What is new in 1.0 (4)

Storyster now has a content filter. It keeps out sexually explicit stories and pictures, gore, hate and instructions for harm, and checks everything on your phone. Shakespeare and the classics stay word for word.

## Testers

Google's page says a personal account made after November 13, 2023 "must run a closed test for their app": 12 testers, 14 days in a row.
Play Console asks this of Storyster too, although MouthLife passed on this account. Then Jeffrey applies for production and answers questions about the test.
Add the Google Group testers-community@googlegroups.com to the closed test, then give Testers Community the join link.
