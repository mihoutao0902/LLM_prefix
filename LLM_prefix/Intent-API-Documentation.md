# Intent-Resolver

Intent-Resolver is a sophisticated, Rust-based backend service designed to act as the core conversational engine for an AI assistant. Its primary function is to deeply understand natural language queries, identify the user's underlying intent, and extract a rich set of structured parameters from the input. This allows for complex, multi-turn interactions and robust task fulfillment.

## Core Concepts

The service is built on a few key architectural ideas:

-   **Intent Recognition**: The first step in processing any user query is to classify it into one of 17 predefined categories. This classification determines which logic path the service will take. The system can distinguish between nuanced intents like a direct command to create a reminder (`USER_REMINDER_REQUEST`) versus a user merely mentioning a future plan (`USER_PENDING_REMINDER_REQUEST`).

-   **LLM-Powered Parameter Extraction**: Once an intent is identified, the service uses a Large Language Model (LLM) with a set of highly specific, task-oriented prompts to extract structured data from the user's text. For example, for a `USER_REMINDER_MODIFY` intent, it can separately identify the original event to be changed and the new event details.

-   **Stateful Follow-ups**: The service is designed for conversation. The `/user-intent/follow-query` endpoint accepts the state from the previous turn (`prev_parameter`), allowing users to make contextual changes and refinements without restating their original request. The service intelligently merges the new information with the old.

-   **Externalized AI Persona**: The AI's backstory, personality, and relationships are not hardcoded. They are loaded from JSON files in the `/data` directory, making the persona easy to modify and expand.

## API Documentation

The service exposes two main endpoints.

### 1. Initial Intent Query

This endpoint is for the first message in a conversation or for any non-contextual query. It performs full intent recognition and parameter extraction.

-   **URL**: `/user-intent/query`
-   **Method**: `POST`

#### Request Format

The request body is a simple JSON object containing the user's raw text input.

```json
{
  "user_input": "Remind me to buy milk tomorrow morning"
}
```

| Field        | Type   | Description          |
| ------------ | ------ | -------------------- |
| `user_input` | String | The user's raw query |

#### Response Format

The response is a JSON object containing the results of the intent processing.

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "user_intent": ["USER_REMINDER_REQUEST"],
    "current_beijing_time": "2024-07-12 10:30:00 Friday",
    "parameter": {
      "UserReminder": {
        "behavior": "buy milk",
        "reminder_start_time": "2024-07-13 08:00:00",
        "reminder_end_time": "2024-07-13 09:00:00",
        "reminder_time_range": "2024-07-13 08:00:00 to 2024-07-13 09:00:00",
        "reminder_theme": "食材采购",
        "reminder_main_theme": "饮食管理",
        "reminder_repeat": "不重复",
        "reminder_type": "Event",
        "is_important": false,
        "is_time_fuzzy": true,
        "reminder_time": null
      }
    }
  }
}
```

| Field                | Type        | Description                                                                                             |
| -------------------- | ----------- | ------------------------------------------------------------------------------------------------------- |
| `code`               | Integer     | Status code. `0` indicates success.                                                                     |
| `message`            | String      | A status message, typically "success".                                                                  |
| `data`               | Object      | The main data payload.                                                                                  |
| `data.user_intent`   | Array       | A list of one or more identified intents (e.g., `USER_REMINDER_REQUEST`, `L_INFO`).                      |
| `data.current_beijing_time` | String | The server's current time in Beijing when the request was processed.                                    |
| `data.parameter`     | Object      | A structured object containing the extracted parameters. The key of this object (e.g., `UserReminder`) corresponds to the primary user intent. See the "Parameter Data Models" section below for details on each type. |

### 2. Follow-up Intent Query

This endpoint is designed to handle the second part of a two-step user query, where the user first provides incomplete information and then clarifies in a subsequent message. Its primary purpose is to **fill in missing (`null`) parameters** from the previous turn.

**Important**: This endpoint is **not** for modifying existing values. It only completes what was previously left incomplete. If a user wishes to change an existing, non-null parameter, a new initial intent query should be started.

-   **URL**: `/user-intent/follow-query`
-   **Method**: `POST`

#### Request Format

The request body includes the new user input and the `parameter` object from the previous API response.

```json
{
  "user_input": "How about next Tuesday afternoon?",
  "prev_parameter": {
    "UserReminderPending": {
      "behavior": "go to the dentist",
      "reminder_start_time": null,
      "reminder_end_time": null,
      "is_time_fuzzy": null
    }
  }
}
```

| Field            | Type   | Description                                                              |
| ---------------- | ------ | ------------------------------------------------------------------------ |
| `user_input`     | String | The user's new, clarifying query.                                        |
| `prev_parameter` | Object | The entire `parameter` object returned from the previous API call. |

#### Response Format

The response contains the merged data, with the newly extracted information filling the `null` fields from the previous state.

```json
{
    "code": 0,
    "message": "success",
    "data": {
        "current_beijing_time": "2024-07-12 10:32:00 Friday",
        "parameter": {
            "UserReminderPending": {
                "behavior": "go to the dentist", // Preserved from previous turn
                "reminder_start_time": "2024-07-16 13:00:00", // Newly filled
                "reminder_end_time": "2024-07-16 18:00:00",   // Newly filled
                "is_time_fuzzy": true // Newly filled
            }
        }
    }
}
```

| Field                | Type   | Description                                                                                                                            |
| -------------------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| `code`               | Integer| Status code. `0` indicates success.                                                                                                    |
| `message`            | String | A status message, typically "success".                                                                                                 |
| `data`               | Object | The main data payload.                                                                                                                 |
| `data.current_beijing_time` | String | The server's current time.                                                                                                     |
| `data.parameter`     | Object | The **merged** parameter object, with newly extracted values filling the `null` fields from the `prev_parameter` object sent in the request. |

### Parameter Data Models

The `parameter` field in the API response can be one of several types, depending on the identified `user_intent`.

#### UserReminder

Used for creating new reminders.

| Field                 | Type    | Description                                                                 |
| --------------------- | ------- | --------------------------------------------------------------------------- |
| `behavior`            | String  | The specific action to be reminded of (e.g., "buy milk").                   |
| `reminder_start_time` | String  | The calculated start time of the event in `YYYY-MM-DD HH:mm:ss` format.     |
| `reminder_end_time`   | String  | The calculated end time of the event.                                       |
| `reminder_time_range` | String  | The full time range as a string.                                            |
| `reminder_theme`      | String  | A specific category for the behavior (e.g., "食材采购").                    |
| `reminder_main_theme` | String  | A broader category for the theme (e.g., "饮食管理").                        |
| `reminder_repeat`     | String  | Repetition frequency: `不重复`, `每天`, `每周`, `每工作日`, `每月`, `每年`. |
| `reminder_type`       | String  | Nature of the reminder: `Obligation`, `Habit`, `Event`.                     |
| `is_important`        | Boolean | Whether the user marked the reminder as important.                          |
| `is_time_fuzzy`       | Boolean | True if the user's time description was vague (e.g., "tomorrow afternoon"). |
| `reminder_time`       | String  | A specific duration for pre-reminders in `dd:hh:mm` format.                 |

#### UserReminderQuery / UserReminderDelete

Used for searching for or deleting existing reminders. The structure is a base set of fields used for filtering.

| Field                 | Type   | Description                                      |
| --------------------- | ------ | ------------------------------------------------ |
| `behavior`            | String | The action to search for.                        |
| `reminder_start_time` | String | The start of the time range to search within.    |
| `reminder_end_time`   | String | The end of the time range to search within.      |
| `reminder_time_range` | String | The full time range string.                      |
| `reminder_theme`      | String | The specific theme to filter by.                 |
| `reminder_main_theme` | String | The main theme to filter by.                     |

#### UserReminderModify

Contains fields for both the original (ori) state to locate the reminder and the new state for the update.

| Field                 | Type    | Description                               |
| --------------------- | ------- | ----------------------------------------- |
| `ori_behavior`        | String  | The original behavior to find the event.  |
| `new_behavior`        | String  | The new behavior to update to.            |
| `ori_start_time`      | String  | Original start time.                      |
| `new_start_time`      | String  | New start time.                           |
| `ori_end_time`        | String  | Original end time.                        |
| `new_end_time`        | String  | New end time.                             |
| `ori_time_range`      | String  | Original time range.                      |
| `new_time_range`      | String  | New time range.                           |
| `ori_reminder_theme`  | String  | Original theme.                           |
| `new_reminder_theme`  | String  | New theme.                                |
| `ori_reminder_main_theme` | String | Original main theme.                    |
| `new_reminder_main_theme` | String | New main theme.                         |
| `ori_is_important`    | Boolean | Original importance status.               |
| `new_is_important`    | Boolean | New importance status.                    |
| `ori_reminder_repeat` | String  | Original repetition rule.                 |
| `new_reminder_repeat` | String  | New repetition rule.                      |

#### UserReminderPending

For when a user mentions a potential future event without explicitly asking for a reminder.

| Field                  | Type    | Description                                                                                             |
| ---------------------- | ------- | ------------------------------------------------------------------------------------------------------- |
| `behavior`            | String  | The specific action to be reminded of (e.g., "buy milk").                   |
| `reminder_start_time` | String  | The calculated start time of the event in `YYYY-MM-DD HH:mm:ss` format.     |
| `reminder_end_time`   | String  | The calculated end time of the event.                                       |
| `reminder_time_range` | String  | The full time range as a string.                                            |
| `reminder_theme`      | String  | A specific category for the behavior (e.g., "食材采购").                    |
| `reminder_main_theme` | String  | A broader category for the theme (e.g., "饮食管理").                        |
| `reminder_repeat`     | String  | Repetition frequency: `不重复`, `每天`, `每周`, `每工作日`, `每月`, `每年`. |
| `reminder_type`       | String  | Nature of the reminder: `Obligation`, `Habit`, `Event`.                     |
| `is_important`        | Boolean | Whether the user marked the reminder as important.                          |
| `is_time_fuzzy`       | Boolean | True if the user's time description was vague (e.g., "tomorrow afternoon"). |
| `reminder_time`       | String  | A specific duration for pre-reminders in `dd:hh:mm` format.                 |
| `is_specific`          | Boolean | Whether the mentioned behavior is a specific, actionable task.                                          |
| `calendar_signal`      | String  | The type of trigger: `pending_event`, `self_directive`, `risk_alert`, `external_demand`, `contingent_task`. |
| `calendar_signal_desc` | String  | A short description of the signal (e.g., "护照快到期").                                                 |
| `focus_condition`      | String  | The condition for a `contingent_task` (e.g., "明天不下雨").                                             |

#### Other Parameter Types

##### LBehavior
For querying L's own actions.
| Field       | Type   | Description         |
| ----------- | ------ | ------------------- |
| `start_time`| String | The start of the time range to search within. |
| `end_time`  | String | The end of the time range to search within.   |

##### UserProposalAction
When the user suggests an activity for L.
| Field       | Type   | Description         |
| ----------- | ------ | ------------------- |
| `behavior`  | String | The suggested action. |
| `start_time`| String | The start of the time range for the action. |
| `end_time`  | String | The end of the time range for the action.   |

##### UserFocusControl
For managing a focus timer.
| Field                     | Type   | Description         |
| ------------------------- | ------ | ------------------- |
| `focus_control_type`      | String | `Start`, `Modify`, `End`, `Break` |
| `focus_control_time`      | String | The duration of the focus session in `dd:hh:mm` format. |
| `focus_control_time_type` | String | `Absolute` or `Relative` |

##### UserSleepControl
For managing sleep.
| Field         | Type   | Description         |
| ------------- | ------ | ------------------- |
| `sleep_time`  | String | The time the user went to sleep. |
| `wake_up_time`| String | The time the user wants to wake up. |

##### UserPlayerControl
For UI navigation.
| Field                 | Type   | Description         |
| --------------------- | ------ | ------------------- |
| `player_control_type` | String | `PlayingView`, `PlaylistView`, `FavoritesView`, `DiscoveryView` |

##### UserBgmControl
For controlling audio playback.
| Field                        | Type    | Description         |
| ---------------------------- | ------- | ------------------- |
| `bgm_control_change_type`    | String  | `Change`, `Previous`, `Next` |
| `bgm_control_replay_count`   | Integer | The number of times to replay the song. |
| `bgm_control_like_action`    | Boolean | `true` to like, `false` to unlike. |
| `bgm_control_dislike_action` | Boolean | `true` to dislike. |
| `bgm_control_loop_mode`      | String  | `Single`, `Sequential`, `Random` |
| `bgm_control_volume_direction`| String | `Increase`, `Decrease` |
| `bgm_control_progress_type`  | String  | `Forward`, `Backward`, `JumpTo` |
| `bgm_control_progress_time`  | String  | The time to jump to in `hh:mm:ss` format. |
| `bgm_control_duration`       | String  | The duration of the playback timer in `hh:mm:ss` format. |
| `bgm_control_opinion_action` | Boolean | `true` to ask for an opinion, `false` to stop an opinion. |

## ⚙️ Configuration

The service is configured via environment variables, typically stored in a `.env` file.

| Variable         | Description                                                                                             | Default                |
| ---------------- | ------------------------------------------------------------------------------------------------------- | ---------------------- |
| `GROQ_API_KEY`   | **Required.** Your API key from Groq.                                                                   | -                      |
| `DEEPSEEK_API_KEY`| **Required.** Your API key from DeepSeek.                                                               | -                      |
| `LLM_SERVICE`    | The LLM provider to use. Options: `groq`, `deepseek`.                                                     | `groq`                 |
| `GROQ_MODEL`     | The specific model to use if `LLM_SERVICE` is `groq`.                                                     | `llama3-70b-8192`      |
| `DEEPSEEK_MODEL` | The specific model to use if `LLM_SERVICE` is `deepseek`.                                                 | `deepseek-chat`        |
| `PORT`           | The network port on which the server will listen.                                                       | `45679`                |

## 📂 Project Structure

```
/
├── data/                   # Contains the AI's core memory and relationship data.
├── scripts/                # Test scripts for API endpoints.
├── src/                    # Source code.
│   ├── llm/                # LLM client and prompt definitions.
│   ├── logic/              # Core business logic for intent processing.
│   ├── web/                # Axum web handlers and data models.
│   └── ...
├── .env.example            # Example environment variables file.
├── Cargo.toml              # Rust project dependencies.
└── README.md               # This file.
```

## 🚀 Setup and Running

### Prerequisites

-   [Rust](https://www.rust-lang.org/tools/install) (latest stable version)
-   An API key from [Groq](https://console.groq.com/keys) or [DeepSeek](https://platform.deepseek.com/api_keys).

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/intent-resolver.git
cd intent-resolver
```

### 2. Configure Environment Variables

Create a `.env` file by copying the example (`cp .env.example .env`) and add your API keys.

### 3. Build and Run

```bash
cargo run --release
```

The server will start on the port specified in your configuration (default: `45679`).

## 🧪 Testing

The project includes a set of test scripts in the `/scripts` directory that use `curl` to hit the running application's endpoints.

To run all tests, execute the master script:
`bash scripts/run_all_tests.sh`

To run a single test:
`bash scripts/test_reminder_create.sh`

## ☁️ Deployment

This application can be deployed to any platform that supports Rust, such as Zeabur, Heroku, or AWS. For platforms like Zeabur, simply connect your forked GitHub repository and set the required environment variables in the service's settings dashboard.