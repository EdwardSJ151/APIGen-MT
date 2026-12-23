# Generated data: what we have and what is missing (2026-12-21)

Source: the cleaned set `runs/v1/clean` (cluster job 6301 = `c2`, fast job = `c3`), 5,199 accepted multi-turn episodes after
the manual cleaning and the cluster2 audit (decision-log section M). Update: after the env fixes and conversation repairs (section M item 9)
the set holds 5,551 multi-turn episodes from c2+c3 (2026-12-22; with the third bundle (decision-log M.12) the clean set is 6,341 multi-turn + 1,777 shared-family episodes; 5,555 before the Nextcloud out-of-office cuts, decision-log M.11); the per-env counts for that set are in `runs/v1/clean/_build/coverage_2026-12-21_repaired.txt`. The tables
below still give the 5,199 state; the categories and gaps they describe are unchanged.
Numbers come from `runs/v1/clean/_build/coverage.py`.

## 1. What exists

Everything is one family: **multi-turn state episodes (`mt_state`) in a single env**. No episode spans two envs (combo 0, coupled 0).

| BFCL v4 category it trains | how we make it | episodes |
|---|---|---|
| multi_turn_base | plain episodes | 2,842 (55%) |
| multi_turn_miss_func | tool_unavailable (tool removed, refusal, restore notice, then act) | 1,412 (27%) |
| multi_turn_miss_param | withheld (a required value missing, assistant asks) | 945 (18%) |
| multi_turn_long_context | the `skewed` world (large results); overlaps the rows above | 1,343 episodes with at least 20k characters of tool output |
| parallel calls inside multi-turn | the teacher's own choice | 19% of assistant call messages; 3,390 episodes have at least one |

Shape: 2 to 8 user turns (most 4 or 5), median 6 calls and 5 distinct tools per episode (90th percentile 10 calls); nearly every
episode includes a write. Menus: base 2,257, with distractor tools 2,112, subset 830. Arms are balanced in almost every env
(A 1,720 / B 1,758 / C 1,721 overall).

Per env (accepted; plain / withheld / tool_unavailable; clusters used out of clusters available for arm A and for arms B/C):

| env | total | A | B | C | plain | withheld | tool_unav | large | clusters A | clusters B/C |
|---|---|---|---|---|---|---|---|---|---|---|
| a019_zammad | 287 | 94 | 94 | 99 | 143 | 72 | 72 | 0 | 22/23 | 22/22 |
| a023_jira | 276 | 92 | 92 | 92 | 136 | 71 | 69 | 0 | 23/25 | 22/22 |
| a018_medusa | 268 | 82 | 94 | 92 | 129 | 75 | 64 | 0 | 18/20 | 15/15 |
| a015_zulip | 267 | 89 | 86 | 92 | 135 | 68 | 64 | 0 | 6/6 | 6/6 |
| a026_column | 264 | 82 | 88 | 94 | 157 | 20 | 87 | 0 | 13/7 | 15/8 |
| a031_redis | 260 | 86 | 87 | 87 | 160 | 21 | 79 | 0 | 17/17 | 18/18 |
| a020_seafile | 255 | 92 | 98 | 65 | 127 | 64 | 64 | 0 | 6/6 | 6/6 |
| a006_stripe | 249 | 81 | 86 | 82 | 158 | 6 | 85 | 0 | 21/23 | 22/22 |
| a017_mastodon | 247 | 81 | 81 | 85 | 120 | 64 | 63 | 0 | 9/9 | 8/8 |
| a029_tesla_fleet | 225 | 74 | 80 | 71 | 124 | 8 | 93 | 0 | 4/4 | 4/4 |
| a012_letta | 224 | 62 | 78 | 84 | 106 | 61 | 57 | 0 | 7/7 | 7/7 |
| a014_nextcloud | 208 | 70 | 70 | 68 | 104 | 53 | 51 | 0 | 6/6 | 5/5 |
| a036_bluesky | 196 | 61 | 69 | 66 | 111 | 17 | 68 | 0 | 8/8 | 8/8 |
| a028_alpaca_broker | 177 | 57 | 59 | 61 | 113 | 7 | 57 | 0 | 9/6 | 13/7 |
| a016_duffel | 144 | 50 | 45 | 49 | 98 | 0 | 46 | 0 | 3/3 | 3/3 |
| a008_exa | 136 | 45 | 39 | 52 | 73 | 29 | 34 | 0 | 2/2 | 2/2 |
| a003_smartcar | 120 | 41 | 39 | 40 | 84 | 1 | 35 | 0 | 4/6 | 5/5 |
| n122_sms77 | 119 | 41 | 40 | 38 | 55 | 32 | 32 | 0 | 2/2 | 2/2 |
| alpaca | 108 | 34 | 36 | 38 | 59 | 26 | 23 | 0 | 4/4 | 2/2 |
| a009_box | 91 | 31 | 27 | 33 | 60 | 0 | 31 | 0 | 5/5 | 5/5 |
| a011_tmforum | 89 | 30 | 30 | 29 | 44 | 24 | 21 | 0 | 21/64 | 35/62 |
| plaid | 88 | 32 | 28 | 28 | 44 | 21 | 23 | 0 | 9/11 | 8/10 |
| zuora_billing | 88 | 25 | 31 | 32 | 48 | 15 | 25 | 0 | 13/17 | 14/14 |
| e039_rebilly_current | 86 | 28 | 31 | 27 | 45 | 25 | 16 | 0 | 16/23 | 17/21 |
| a034_mobilerun | 84 | 28 | 27 | 29 | 41 | 21 | 22 | 0 | 7/8 | 8/8 |
| a004_drive | 78 | 38 | 20 | 20 | 46 | 11 | 21 | 0 | 3/3 | 5/5 |
| digitalocean_platform | 66 | 17 | 23 | 26 | 28 | 23 | 15 | 0 | 14/36 | 23/36 |
| a005_tavily | 62 | 15 | 25 | 22 | 36 | 14 | 12 | 0 | 1/1 | 1/1 |
| a033_appium_android | 55 | 24 | 30 | 1 | 27 | 20 | 8 | 0 | 6/8 | 7/8 |
| l003_fiction_fandom | 50 | 17 | 20 | 13 | 35 | 0 | 15 | 0 | 4/7 | 3/6 |
| a027_firecrawl | 45 | 20 | 13 | 12 | 22 | 10 | 13 | 0 | 3/3 | 2/2 |
| a035_1nce_iot | 42 | 14 | 16 | 12 | 20 | 12 | 10 | 0 | 3/5 | 5/5 |
| n081_spotify_read | 39 | 16 | 12 | 11 | 20 | 9 | 10 | 0 | 4/4 | 4/4 |
| a025_shippo | 37 | 12 | 13 | 12 | 20 | 9 | 8 | 0 | 2/3 | 4/4 |
| a030_docker_engine | 33 | 8 | 11 | 14 | 23 | 0 | 10 | 0 | 3/3 | 3/3 |
| a013_mem0 | 30 | 9 | 10 | 11 | 15 | 7 | 8 | 0 | 1/1 | 1/1 |
| a032_android_management | 23 | 7 | 6 | 10 | 22 | 0 | 1 | 0 | 1/1 | 1/1 |
| n068_flightera | 22 | 8 | 7 | 7 | 15 | 7 | 0 | 0 | 1/1 | 1/1 |
| a001_newton | 21 | 8 | 6 | 7 | 12 | 9 | 0 | 0 | 1/1 | 1/1 |
| e017_near_country_cities_listings | 14 | 8 | 6 | 0 | 9 | 5 | 0 | 0 | 2/3 | 2/2 |
| n045_currency_exchange | 13 | 4 | 5 | 4 | 9 | 4 | 0 | 0 | 1/1 | 1/1 |
| a002_mathjs | 13 | 7 | 0 | 6 | 9 | 4 | 0 | 0 | 1/1 | 1/1 |

\* more clusters used than the current cluster file lists: the cluster files of these envs were rebuilt after the c2 run, so c2
episodes carry older cluster ids.

## 2. What is missing

### 2.1 Envs with no data (20 of 62)
bunq_banking (fixed, regenerating on the next run), n125_personio_hr, stackexchange_qa, e072_forecast_hourly_conditions,
spoonacular_kitchen, l013_scholarly, fec_campaign_finance, e042_trakt_tv, e048_contacts_rotation_contact,
e038_guardduty_members_account, e032_customer_profiles_object, e055_apache_check_clear, e045_appconfig_configuration_profile,
e034_codepipeline, e061_task_activity_datapipeline, n062_viator_tours, n131_rushtranslate, n128_company_registry,
twelve_data_markets, n009_azure_personalizer. Bunq aside, these come after e017 in the run order and crashed when the first fast
run lost its teacher on 12-19; the resumed run regenerates them.

### 2.2 Whole families never generated (they run only after all multi-turn envs are done)
| family | BFCL v4 category | configured quota |
|---|---|---|
| single-turn calls (one reply, one or more calls, including parallel and parallel-multiple) | simple, multiple, parallel, parallel_multiple; live_* | 24 per env |
| abstention (no tool fits; the right answer is no call) | irrelevance, live_irrelevance, live_relevance | 12 per env |
| memory (key-value, vector, recursive summary backends) | memory_kv, memory_vector, memory_rec_sum | 300 per backend (fast job: 165) |
| web search (search plus page fetch, with and without snippets) | web_search_base, web_search_no_snippet | 500 total (fast job: 275) |
| format sensitivity / non-Python simple (Java, JavaScript) | format_sensitivity, simple_java, simple_javascript | not planned |

### 2.3 Gaps inside the multi-turn data
- **withheld (miss_param) is thin or missing in 9 envs**: duffel 0, box 0, docker 0, l003 0, android_management 0, smartcar 1,
  stripe 6, alpaca_broker 7, tesla 8 (and column 20, redis 21, bluesky 18). Cause: the generator found few required free-text
  values to hold back in those menus (withheld needs one). Overall withheld is 18% against a configured 25%.
- **tool_unavailable missing in 5 small envs**: flightera, newton, mathjs, currency_exchange, e017 (read-only envs; miss_func
  needs a removable tool the user's goal depends on).
- **No cross-env episodes** (combo/coupled 0): BFCL multi-turn tasks often mix two APIs (e.g. file system plus messaging); we
  have none.
- **Axes switched off**: user-caused failure and recovery (0), a turn answerable without a call (0), enum stripping (0). These are
  in the method but 0 in `configs/v1.json`.
- **Clusters not reached**: tmforum 21 of 64, digitalocean 14 of 36, rebilly 16 of 23, plaid 9 of 11, l003 4 of 7, 1nce 3 of 5,
  smartcar 4 of 6, appium 6 of 8 (arm A). Large envs got the same per-env quota as small ones, so wide envs are under-covered.
- **Small envs are tiny**: 13 to 23 episodes for mathjs, currency_exchange, e017, newton, flightera, android_management.
- **Env bugs keep some flows out**: Android account id, Duffel group_id, write no-ops in DigitalOcean, Zuora, Medusa and sms77
  (episodes on these flows were dropped in the cleaning; the cluster2 audit added Letta embedding/privileged tools, Duffel email,
  Mastodon follow/mute options, Nextcloud group display names, Medusa option ranks and return-reason parents, Column check-issuing flags).

## 3. Proposed next generation round (to decide)
1. Finish the resumed fast run (20 envs), then the shared families: single-turn, abstention, memory, web search. These cover the
   BFCL categories we have no data for at all.
2. Targeted multi-turn top-ups: withheld for the 9 thin envs (needs a generator change: allow holding back ids and enum values
   the user would know, not only free text), clusters not reached in tmforum, digitalocean, rebilly (quota per cluster, not per env).
3. Cross-env episodes (two envs in one conversation), and the failure/recovery and no-call-turn axes.
4. After the env fixes (Android, Duffel, DigitalOcean, Zuora, Medusa, sms77), regenerate the flows that were dropped.

## Tool usage per env (2026-12-22, all cleaned data: c2+c3+c4 multi-turn and the shared families)

Distinct tools called out of the env's tools (probe tool list); top-5 share = calls on the env's five most-called tools. Lowest coverage first, for targeting later generation at unused tools. Also in `runs/v1/clean/_build/tool_usage_2026-12-22.md`.

| env | tools | used | coverage | episodes | calls | top-5 share |
|---|---|---|---|---|---|---|
| a011_tmforum | 1707 | 371 | 22% | 110 | 570 | 6% |
| digitalocean_platform | 981 | 304 | 31% | 113 | 593 | 10% |
| a009_box | 295 | 118 | 40% | 114 | 623 | 24% |
| e039_rebilly_current | 609 | 271 | 44% | 107 | 567 | 9% |
| twelve_data_markets | 142 | 64 | 45% | 44 | 157 | 23% |
| plaid | 344 | 161 | 47% | 112 | 577 | 16% |
| l003_fiction_fandom | 222 | 105 | 47% | 79 | 413 | 25% |
| stackexchange_qa | 177 | 84 | 47% | 66 | 311 | 32% |
| spoonacular_kitchen | 198 | 97 | 49% | 56 | 251 | 25% |
| zuora_billing | 428 | 216 | 50% | 111 | 626 | 12% |
| e042_trakt_tv | 343 | 177 | 52% | 104 | 532 | 10% |
| a016_duffel | 105 | 56 | 53% | 194 | 1161 | 28% |
| a019_zammad | 661 | 379 | 57% | 316 | 2055 | 19% |
| a020_seafile | 251 | 145 | 58% | 276 | 1812 | 17% |
| a030_docker_engine | 108 | 63 | 58% | 64 | 292 | 29% |
| a033_appium_android | 222 | 130 | 59% | 76 | 490 | 34% |
| a014_nextcloud | 215 | 127 | 59% | 258 | 1674 | 25% |
| a013_mem0 | 27 | 16 | 59% | 156 | 1908 | 89% |
| a006_stripe | 703 | 431 | 61% | 297 | 1604 | 8% |
| a018_medusa | 490 | 303 | 62% | 308 | 1977 | 11% |
| a023_jira | 630 | 395 | 63% | 304 | 1990 | 13% |
| a012_letta | 249 | 161 | 65% | 394 | 3350 | 53% |
| a026_column | 268 | 176 | 66% | 300 | 1729 | 13% |
| a031_redis | 579 | 385 | 66% | 380 | 4222 | 56% |
| e072_forecast_hourly_conditions | 69 | 47 | 68% | 44 | 170 | 31% |
| a035_1nce_iot | 126 | 86 | 68% | 71 | 467 | 41% |
| a034_mobilerun | 245 | 169 | 69% | 104 | 657 | 20% |
| a029_tesla_fleet | 135 | 97 | 72% | 248 | 1490 | 17% |
| a032_android_management | 36 | 26 | 72% | 46 | 173 | 46% |
| a004_drive | 106 | 77 | 73% | 98 | 517 | 29% |
| alpaca | 106 | 77 | 73% | 139 | 814 | 27% |
| a017_mastodon | 282 | 208 | 74% | 297 | 1729 | 10% |
| n125_personio_hr | 65 | 49 | 75% | 65 | 332 | 28% |
| a036_bluesky | 240 | 181 | 75% | 220 | 1090 | 14% |
| a015_zulip | 178 | 136 | 76% | 291 | 1721 | 25% |
| a025_shippo | 94 | 73 | 78% | 59 | 230 | 20% |
| a008_exa | 64 | 51 | 80% | 173 | 969 | 30% |
| n081_spotify_read | 96 | 77 | 80% | 66 | 297 | 22% |
| l013_scholarly | 78 | 63 | 81% | 44 | 207 | 31% |
| a027_firecrawl | 57 | 47 | 82% | 66 | 318 | 34% |
| n009_azure_personalizer | 29 | 24 | 83% | 59 | 263 | 52% |
| e038_guardduty_members_account | 102 | 86 | 84% | 85 | 464 | 23% |
| e032_customer_profiles_object | 115 | 98 | 85% | 86 | 499 | 17% |
| e055_apache_check_clear | 73 | 64 | 88% | 65 | 320 | 22% |
| a028_alpaca_broker | 165 | 145 | 88% | 201 | 1165 | 16% |
| e034_codepipeline | 44 | 39 | 89% | 64 | 341 | 39% |
| e017_near_country_cities_listings | 42 | 38 | 90% | 43 | 270 | 47% |
| e048_contacts_rotation_contact | 39 | 36 | 92% | 56 | 356 | 40% |
| n045_currency_exchange | 26 | 24 | 92% | 34 | 89 | 42% |
| n068_flightera | 15 | 14 | 93% | 43 | 213 | 51% |
| a003_smartcar | 125 | 117 | 94% | 140 | 770 | 22% |
| n128_company_registry | 34 | 32 | 94% | 44 | 179 | 40% |
| n122_sms77 | 43 | 42 | 98% | 142 | 909 | 30% |
| e045_appconfig_configuration_profile | 56 | 55 | 98% | 68 | 407 | 22% |
| a001_newton | 15 | 15 | 100% | 41 | 203 | 65% |
| a002_mathjs | 2 | 2 | 100% | 32 | 91 | 100% |
| a005_tavily | 13 | 13 | 100% | 360 | 1861 | 92% |
| e061_task_activity_datapipeline | 39 | 39 | 100% | 59 | 349 | 41% |
| fec_campaign_finance | 10 | 10 | 100% | 43 | 190 | 68% |
| n062_viator_tours | 28 | 28 | 100% | 50 | 238 | 41% |
| n131_rushtranslate | 20 | 20 | 100% | 47 | 233 | 57% |

Total: 7140 of 12966 tools used (55%) across 61 envs, 8132 episodes.
