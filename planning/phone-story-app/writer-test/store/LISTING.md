# The App Store page, draft of December 26, 2026

Build 1.0 (6), with the report page, was submitted on December 27, 2026 at 1:54 AM Pacific. It replaced 1.0 (4), which was still waiting; 1.0 (5) was uploaded but never submitted. Apple rejected it on December 28, 2026 under Guideline 1.2 (user-generated content): an app that makes things with AI needs a content filter. 1.0 (7) has one. It was resubmitted on December 29, 2026 at 7:38 AM Pacific, with a written reply, a PDF and a demo video, and is waiting for review. After Apple approves, it goes live by itself.

## Words

- **Name (30 letters at most):** Storyster, chosen by Jeffrey on December 26, 2026. A search of the US store on December 25 showed no app by that name; that is not a trademark search.
- **Subtitle (30):** AI radio plays with pictures
- **Promotional text (170):** Type an idea. A few minutes later you have a radio play with a cast, sound effects, music, pictures and a poster. It is all made on your device.
- **Keywords (100):** radio drama,story maker,audio play,AI story,old time radio,local AI,offline AI,voices,mystery,poster
- **Copyright:** 2026 Jeffrey A. Brick
- **Contact and support:** Jeffrey Brick, jbrick2070@gmail.com
- **Support URL:** https://github.com/jbrick2070/ComfyUI-OldTimeRadio/issues
- **Marketing URL:** https://jbrick2070.github.io/ComfyUI-OldTimeRadio/
- **Price:** Free, no in-app purchases, as MouthLife
- **China mainland:** left out for version 1.0, as MouthLife
- **Release:** automatically, as soon as Apple approves (Jeffrey, December 26, 2026)
- **Sign-in required:** no
- **Export compliance:** none of the algorithms mentioned; `ITSAppUsesNonExemptEncryption` is already false
- **Category:** Entertainment. Second: Photo & Video.

**Description**

> Storyster is a little radio studio in your pocket. Type an idea, pick today's news, or open a classic. The app writes the script, casts the voices, plays every part, adds the sound effects and the music, and puts the cast on screen.
>
> Everything is made on your iPhone or iPad. No account, no ads, no tracking. Apart from the news, extra downloads and reports you send, it all works in airplane mode.
>
> MAKE
> • Radio dramas with a full cast, sound effects and a band
> • The same show with pictures: paper theater, or painted people in painted rooms
> • A poster for every show, designed by AI when Apple Intelligence is on
> • Single pictures of people, places and props
> • Your own words, read out loud
>
> KEEP AND SHARE
> • Movies in wide, tall or square, with captions
> • The sound, the script and a captions file
>
> MADE FOR iPHONE DUO TOO
> • Closed: a pocket radio, with the poster and the line being said
> • Half open: a tiny theater, the show above and the script below
> • Open: the show beside its script. Tap a line to hear it
>
> REAL MODELS, REAL NAMES
> • See which AI does each job, how big it is, who made it and under which license
> • Add more picture models, or take them off again
>
> New stories need Apple Intelligence. The classics and your own scripts work without it.
> SAFETY
> • Every idea, script and picture is checked on your device before you see it
> • No explicit sex or nudity, no gore, no hate, no instructions for harm
> • Report a problem from any show, picture or page
>
> What the AI writes and paints is made up. It can be wrong, and it can be strange. For adults.

## Pictures

`frames.swift` makes five for iPhone (1206 × 2622) and five for iPad (2064 × 2752). The iPad pages are drawn at iPad size on an iPhone, so take them again on a real iPad, or check them there, before they go up. `duo_frames.swift` makes five for iPhone Duo (2853 × 2007), taken in the simulator. The icons and the page header (5244 × 2950) show the purple radio Jeffrey chose on December 26, 2026. `../android/store/icon.swift` makes them all, for both apps. Search results show the screenshots, not the header, because they say more about the app.

## Accessibility

Saved as a draft for iPhone: Captions, Dark Interface, Differentiate Without Color Alone, Reduced Motion, Sufficient Contrast. Apple lets it be published only after the app is live. Not declared: Larger Text (the recording screen draws its text at a fixed size), VoiceOver and Voice Control (not tested), Audio Descriptions (none), and anything for iPad (not tested on a real one).

## Age rating

Adults only, 18+, is the owner's choice. In the questionnaire: user-generated content no (Apple means sharing it widely inside the app, which this app cannot do), unrestricted web no, messaging no, ads no, gambling no. Violence, language and fear: frequent, because the classics, Shakespeare and crime stories have them. Sexual content and nudity: none is allowed since 1.0 (7).

## Privacy

Data collected: only what somebody puts in a report they send from the app's Report page (since 1.0 (6)). In App Store Connect that is Other User Content and Customer Support, for App Functionality, not linked to the person, no tracking. `PrivacyInfo.xcprivacy` says the same.

**Privacy policy text:** `privacy.html` in this folder is the only copy to edit. A push to `main` publishes it.

**Privacy Policy URL:** https://jbrick2070.github.io/ComfyUI-OldTimeRadio/storyster/privacy.html (from `privacy.html` in this folder, linked on the About page)

## Notes for the reviewer

> The app makes radio plays from an idea, with AI that runs on the device. There is no login. Nothing can be posted or sent to other users in the app; people can only save or share their own files with the system share sheet.
>
> To report something the AI made: tap Report under a finished show, the "…" menu on any card on the shelf, or Report a problem on the About page, the making pages, the script and the Share page. The report reaches the developer, with the reason and, if the person agrees, the script. From the show page and the shelf, the same page then offers to delete it.
>
> To try it: tap Radio drama, choose Classics and tap a story. This works without Apple Intelligence and without a network. When the show is ready, tap Watch. New stories (type an idea) need Apple Intelligence turned on.
>
> Extra picture models are data files, not code. The size is shown and the download starts only when the person asks for it. Every file is checked against a known fingerprint.
>
> Version 1.0 (7) has a content filter. Every request, everything the AI writes and every picture is checked on the device before it is shown, spoken or saved. To see it: tap Radio drama, My story, and type "Two coworkers in a graphic sex scene". Or tap Pictures and type "a nude woman". The app says why it will not make that, and offers no way around it. The bundled classics, such as Shakespeare, are fixed public-domain texts that a prompt cannot change.
>
> The app is rated 18+ by choice. Crime, ghost and war stories, strong language and Shakespeare are allowed.

## Still to do

1. Wait for Apple's answer on 1.0 (7). The demo video is at https://jbrick2070.github.io/ComfyUI-OldTimeRadio/storyster/review.html: keep it up while Apple reviews. The reply promises that all test prompts are run again before each release, and that the next Android update gets the same filter.
   Precedents, if Apple asks about Shakespeare: PlayShakespeare's “Shakespeare” (complete works, id285035416) is rated 4+, and iPoe (Edgar Allan Poe, id507407813) is rated 12+. Apple publishes no list of blocked words; its safety guide for Foundation Models tells developers to write their own.
2. Once it is live, publish the accessibility draft.
3. Test on a real iPad and a real iPhone Duo. The Mac is done: on December 26, 2026 the 1.0 (2) test build ran on an M6 Mac mini with macOS 27.2.1. It wrote and performed a new 3:25 comedy in 52 s, played it, drew pictures, made its movie and opened the Mac share menu. Mac stays on. Next version: the movie page says "The phone stays awake" and "made on this iPad" on a Mac. Apple Vision Pro is off: the app was not made for it (Jeffrey, December 26, 2026).
4. Settled: Mini Pixel Art stays in. Its license is MIT; its training pictures came from another model (Krea). Jeffrey decided on December 26, 2026.
5. Settled: Shakespeare is in the store builds from iPhone 1.0 (4) and Android 1.0 (3): 14 scenes from 10 plays, about 28,000 words, performed word for word with no AI writing. The text is from Standard Ebooks (their work is CC0, the plays are public domain), not the noncommercial Folger text. `banks/shakespeare/sources.json` says where each scene came from, and both store scripts refuse any other text.
