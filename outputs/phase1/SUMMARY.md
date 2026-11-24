# Phase 1 summary

- examples: 16521  partitions: {'train': 11514, 'dev': 2033, 'test': 2974}
- scenarios: 18  intents: 60
- scenario sizes: {'alarm': 3, 'audio': 4, 'calendar': 3, 'cooking': 2, 'datetime': 2, 'email': 4, 'general': 3, 'iot': 9, 'lists': 3, 'music': 4, 'news': 1, 'play': 5, 'qa': 5, 'recommendation': 3, 'social': 2, 'takeaway': 2, 'transport': 4, 'weather': 1}
- intents missing per partition: {'train': [], 'dev': ['audio_volume_other'], 'test': ['cooking_query']}
- cross-split duplicate texts: 241; test utterances whose text is in train: 153; conflicting-label texts: 36

| cell | #splits | feasible sets | test unknown prevalence (min–max) | train known (min–max) |
|---|---|---|---|---|
| R1 k50 | 10 | 118,264,581,564,861,424 | 0.427–0.570 | 5167–6522 |
| R1 k75 | 10 | 53,194,089,192,720 | 0.189–0.413 | 6836–9334 |
| R2 k50 | 10 | 12,452 | 0.447–0.634 | 4323–6546 |
| R2 k75 | 10 | 2,452 | 0.193–0.345 | 7441–9254 |
| R3 k50 | 10 | 1,943,491,573,173,000 | 0.398–0.479 | 6031–7090 |
| R3 k75 | 10 | 20,615,650,492,334 | 0.185–0.304 | 7996–9469 |

Unknown-intent coverage (how many splits each intent is unknown in, all cells):
alarm_query:23, alarm_remove:27, alarm_set:22, audio_volume_down:20, audio_volume_mute:21, audio_volume_other:20, audio_volume_up:19, calendar_query:25, calendar_remove:21, calendar_set:26, cooking_query:19, cooking_recipe:31, datetime_convert:22, datetime_query:25, email_addcontact:20, email_query:22, email_querycontact:23, email_sendemail:20, general_greet:23, general_joke:27, general_quirky:20, iot_cleaning:24, iot_coffee:18, iot_hue_lightchange:29, iot_hue_lightdim:19, iot_hue_lightoff:22, iot_hue_lighton:25, iot_hue_lightup:18, iot_wemo_off:17, iot_wemo_on:13, lists_createoradd:29, lists_query:21, lists_remove:32, music_dislikeness:24, music_likeness:27, music_query:22, music_settings:21, news_query:16, play_audiobook:27, play_game:26, play_music:19, play_podcasts:22, play_radio:18, qa_currency:28, qa_definition:24, qa_factoid:18, qa_maths:25, qa_stock:20, recommendation_events:27, recommendation_locations:28, recommendation_movies:28, social_post:22, social_query:25, takeaway_order:27, takeaway_query:23, transport_query:21, transport_taxi:21, transport_ticket:16, transport_traffic:17, weather_query:15
