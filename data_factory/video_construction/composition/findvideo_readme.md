---
language:
- en
license: cc
size_categories:
- 10K<n<100K
task_categories:
- visual-question-answering
- video-text-to-text
dataset_info:
  features:
  - name: mp4
    dtype: binary
  - name: json
    struct:
    - name: content_fine_category
      dtype: string
    - name: content_metadata
      struct:
      - name: characterList
        list:
        - name: characterId
          dtype: string
        - name: description
          dtype: string
        - name: name
          dtype: string
      - name: description
        dtype: string
      - name: fps
        dtype: float64
      - name: qAndA
        list:
        - name: answer
          dtype: string
        - name: question
          dtype: string
      - name: scenes
        list:
        - name: activities
          list:
          - name: description
            dtype: string
          - name: timestamp
            struct:
            - name: end_timestamp
              dtype: string
            - name: start_timestamp
              dtype: string
        - name: audioVisualCorrelation
          dtype: float64
        - name: cast
          sequence: string
        - name: characterInteraction
          list:
          - name: characters
            sequence: string
          - name: description
            dtype: string
        - name: contextualRelevance
          dtype: string
        - name: dynamismScore
          dtype: float64
        - name: mood
          struct:
          - name: description
            dtype: string
          - name: keyMoments
            list:
            - name: changeDescription
              dtype: string
            - name: timestamp
              dtype: string
        - name: narrativeProgression
          list:
          - name: description
            dtype: string
          - name: timestamp
            dtype: string
        - name: props
          list:
          - name: name
            dtype: string
          - name: timestamp
            struct:
            - name: end_timestamp
              dtype: string
            - name: start_timestamp
              dtype: string
        - name: sceneId
          dtype: int64
        - name: thematicElements
          dtype: string
        - name: timestamps
          struct:
          - name: end_timestamp
            dtype: string
          - name: start_timestamp
            dtype: string
        - name: title
          dtype: string
        - name: videoEditingDetails
          list:
          - name: description
            dtype: string
          - name: timestamps
            struct:
            - name: end_timestamp
              dtype: string
            - name: start_timestamp
              dtype: string
      - name: storylines
        struct:
        - name: climax
          struct:
          - name: description
            dtype: string
          - name: timestamp
            dtype: string
        - name: description
          dtype: string
        - name: scenes
          sequence: int64
      - name: title
        dtype: string
      - name: trimmingSuggestions
        list:
        - name: description
          dtype: string
        - name: timestamps
          struct:
          - name: end_timestamp
            dtype: string
          - name: start_timestamp
            dtype: string
    - name: content_parent_category
      dtype: string
    - name: duration_seconds
      dtype: int64
    - name: original_json_filename
      dtype: string
    - name: original_video_filename
      dtype: string
    - name: resolution
      dtype: string
    - name: text_to_speech
      dtype: string
    - name: text_to_speech_word_count
      dtype: int64
    - name: timecoded_text_to_speech
      list:
      - name: end
        dtype: string
      - name: start
        dtype: string
      - name: text
        dtype: string
    - name: youtube_age_limit
      dtype: int64
    - name: youtube_categories
      sequence: string
    - name: youtube_channel
      dtype: string
    - name: youtube_channel_follower_count
      dtype: int64
    - name: youtube_comment_count
      dtype: int64
    - name: youtube_description
      dtype: string
    - name: youtube_like_count
      dtype: int64
    - name: youtube_tags
      sequence: string
    - name: youtube_title
      dtype: string
    - name: youtube_upload_date
      dtype: string
    - name: youtube_view_count
      dtype: int64
  splits:
  - name: train
    num_bytes: 678002078273
    num_examples: 43751
  download_size: 673393341968
  dataset_size: 678002078273
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
extra_gated_prompt: '## Terms of Use for FineVideo

  FineVideo dataset is a collection of over 43.000 YouTube videos. We ask that you
  read and acknowledge the following points before using the dataset:

  1. FineVideo is a collection of Creative Commons videos. Any use of all or part
  of the videos must abide by the terms of the original licenses, including attribution
  clauses when relevant. We facilitate this by providing provenance information for
  each data point.

  2. FineVideo is regularly updated to enact validated data removal requests. By clicking
  on "Access repository", you agree to update your own version of FineVideo to the
  most recent usable version specified by the maintainers in [the following thread](https://huggingface.co/datasets/HuggingFaceFV/finevideo/discussions/2).
  If you have questions about dataset versions and allowed uses, please also ask them
  in the dataset''s [community discussions](https://huggingface.co/datasets/HuggingFaceFV/finevideo/discussions/3).
  We will also notify users via email when the latest usable version changes.

  3. To host, share, or otherwise provide access to FineVideo, you must include [these
  Terms of Use](https://huggingface.co/datasets/HuggingFaceFV/finevideo#terms-of-use-for-finevideo)
  and require users to agree to it.


  By clicking on "Access repository" below, you accept that your contact information
  (email address and username) can be shared with the dataset maintainers as well.'
extra_gated_fields:
  Email: text
  I have read the License and agree with its terms: checkbox
tags:
- video
---

# FineVideo

<center>
  <img src="https://huggingface.co/datasets/HuggingFaceFV/images/resolve/main/logo.png" alt="FineVideo">
</center>

- [FineVideo](#finevideo)
   * [Description](#description)
      + [Dataset Explorer](#dataset-explorer)
      + [Revisions](#revisions)
      + [Dataset Distribution](#dataset-distribution)
   * [How to download and use FineVideo](#how-to-download-and-use-finevideo)
      + [Using `datasets`](#using-datasets)
      + [Using `huggingface_hub`](#using-huggingface_hub)
      + [Load a subset of the dataset](#load-a-subset-of-the-dataset)
   * [Dataset Structure](#dataset-structure)
      + [Data Instances](#data-instances)
      + [Data Fields](#data-fields)
   * [Dataset Creation](#dataset-creation)
   * [License CC-By](#license-cc-by)
   * [Considerations for Using the Data](#considerations-for-using-the-data)
      + [Social Impact of Dataset](#social-impact-of-dataset)
      + [Discussion of Biases](#discussion-of-biases)
   * [Additional Information](#additional-information)
      + [Credits](#credits)
      + [Future Work](#future-work)
      + [Opting out of FineVideo](#opting-out-of-finevideo)
      + [Citation Information](#citation-information)
   * [Terms of use for FineVideo](#terms-of-use-for-finevideo)

## Description

This dataset opens up new frontiers in video understanding, with special focus on the tricky tasks of mood analysis, storytelling and media edition in multimodal settings. 

It's packed with detailed notes on scenes, characters, plot twists, and how audio and visuals play together, making it a versatile tool for everything from beefing up pre-trained models to fine-tuning AI for specific video tasks. 

What sets this dataset apart is its focus on capturing the emotional journey and narrative flow of videos - areas where current multimodal datasets fall short - giving researchers the ingredients to cook up more context-savvy video analysis models.

### Dataset Explorer

You can explore the dataset directly from your browser in the [FineVideo Space](https://huggingface.co/spaces/HuggingFaceFV/FineVideo-Explorer).

<center>
  <a href="https://huggingface.co/spaces/HuggingFaceFV/FineVideo-Explorer">
    <img src="https://huggingface.co/datasets/HuggingFaceFV/images/resolve/main/finevideo.gif" alt="FineVideo Explorer" style="width:50%;">
  </a>
</center>

### Revisions

| Date     | Changes                                 |
|----------|-----------------------------------------|
| Sept '24 | Initial release of FineVideo            |
| Nov '24  | Addition of time-coded speech-to-text   |



### Dataset Distribution

This comprehensive dataset includes:

- 43,751 videos
- An average video length of 4.7 minutes with approximately 3,425 hours of content
- Content from 122 categories with 358.61 videos per category on average

<center>
  <img src="https://huggingface.co/datasets/HuggingFaceFV/images/resolve/main/categories_plot.png" alt="Content categories">
</center>

The videos were originally shared on YouTube under Creative Commons Attribution (CC-BY) licenses. FineVideo obtained these videos along with their speech-to-text transcriptions from [YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons), a project that aggregates audio transcripts of CC-BY licensed YouTube videos.


## How to download and use FineVideo

### Using `datasets`

```python
from datasets import load_dataset
import os

#full dataset (600GB of data)
dataset = load_dataset("HuggingFaceFV/finevideo", split="train")
print(dataset[0]['json']) # Access the metadata and speech to text of the first sample
dataset['0']['mp4'] # Access the video

#dataset streaming (will only download the data as needed)
dataset = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)
sample = next(iter(dataset))
print(sample['json'])

with open('sample.mp4', 'wb') as video_file:
    video_file.write(sample['mp4'])

```

### Using `huggingface_hub`

```python
from huggingface_hub import snapshot_download
folder = snapshot_download('HuggingFaceFV/finevideo',
                           repo_type='dataset',
                           local_dir='./finevideo/')
```

### Load a subset of the dataset
To load just a subset from a given ```content_parent_category``` such as 'Sports' you may use the following script: 
```python
from datasets import load_dataset
import json
import os

# Load the dataset in streaming mode
dataset = load_dataset("HuggingFaceFV/finevideo", split="train", streaming=True)

# Define the category you want to filter by
desired_category = 'Your_Category_Here'  # Replace with your desired category

def is_desired_category(sample):
    return sample['json']['content_parent_category'] == desired_category

filtered_dataset = filter(is_desired_category, dataset)

# Create directories to save videos and metadata
os.makedirs("videos", exist_ok=True)
os.makedirs("metadata", exist_ok=True)

for idx, sample in enumerate(filtered_dataset):
    video_filename = f"videos/sample_{idx}.mp4"
    with open(video_filename, 'wb') as video_file:
        video_file.write(sample['mp4'])

    json_filename = f"metadata/sample_{idx}.json"
    with open(json_filename, 'w') as json_file:
        json.dump(sample['json'], json_file)
```

## Dataset Structure

### Data Instances

Each data instance has a video and a metadata part. In metadata we can find different collections of metadata:

- technical metadata (i.e. resolution, duration)
- title level metadata (content fine / parent categories)
- youtube details (i.e. channel, title, view count)
- speech to text of the full video
- timecode-level metadata (i.e. beginning / end of scenes, activities, object appearances)

```json
{
    "content_fine_category": "Engineering Projects",
    "content_metadata": {
        "characterList": [
            {
                "characterId": "1",
                "description": "A young woman with long blonde hair, wearing a grey shirt and an orange safety vest. She is a participant in the heavy equipment operators course.",
                "name": "Sara Paynton"
            }
            // ... (other characters omitted for brevity)
        ],
        "description": "A video highlighting the Heavy Equipment Operators course, focusing on its benefits, collaboration between institutions, and testimonials from clients and coordinators.",
        "fps": 23.976024615513296,
        "scenes": [
            {
                "activities": [
                    {
                        "description": "Sara stands in front of a 'Heavy Equipment Operator Training Centre' sign and talks about the course.",
                        "timestamp": {
                            "end_timestamp": "00:00:09.009",
                            "start_timestamp": "00:00:00.000"
                        }
                    }
                    // ... (other activities omitted for brevity)
                ],
                "audioVisualCorrelation": 0.8,
                "cast": ["Sara Paynton"],
                "characterInteraction": [],
                "contextualRelevance": "The visuals of heavy equipment in action create a sense of excitement and potential for those interested in this field.",
                "dynamismScore": 0.7,
                "mood": {
                    "description": "Excited",
                    "keyMoments": []
                },
                "narrativeProgression": [
                    {
                        "description": "Introduction to the training center and Sara's presence.",
                        "timestamp": "00:00:00.000"
                    }
                    // ... (other narrative progression points omitted for brevity)
                ],
                "props": [
                    {
                        "name": "'Heavy Equipment Operator Training Centre' sign, construction site in the background.",
                        "timestamp": {
                            "end_timestamp": "00:00:09.009",
                            "start_timestamp": "00:00:00.000"
                        }
                    }
                    // ... (other props omitted for brevity)
                ],
                "sceneId": 1,
                "thematicElements": "Importance of training, career opportunities, personal growth.",
                "timestamps": {
                    "end_timestamp": "00:00:28.779",
                    "start_timestamp": "00:00:00.000"
                },
                "title": "Introductory Scenes",
                "videoEditingDetails": [
                    {
                        "description": "Fade in from black, slow zoom into the sign.",
                        "timestamps": {
                            "end_timestamp": "00:00:09.009",
                            "start_timestamp": "00:00:00.000"
                        }
                    }
                    // ... (other video editing details omitted for brevity)
                ]
            }
            // ... (other scenes omitted for brevity)
        ],
        "storylines": {
            "climax": {
                "description": "High success and employment rates emphasized by Bill Everitt.",
                "timestamp": "00:01:45.981"
            },
            "description": "Stories surrounding the Heavy Equipment Operators Course, featuring its success, training benefits, and client experiences.",
            "scenes": [1, 2, 3, 4, 5]
        },
        "title": "Heavy Equipment Operators Course Promo"
    },
    "content_parent_category": "Education",
    "duration_seconds": 208,
    "resolution": "640x360",
    "youtube_title": "Training Heavy Equipment Operators",
    "youtube_upload_date": "20160511",
    "youtube_view_count": 89462
}
```

### Data Fields

```python
{
  "resolution": "string",  # Video resolution, e.g. "640x360"
  "duration_seconds": int,  # Duration of the video in seconds
  "content_parent_category": "string",  # Broad category of the content
  "content_fine_category": "string",  # Specific category of the content
  "youtube_title": "string",  # Title of the YouTube video
  "youtube_description": "string",  # Description of the YouTube video
  "text_to_speech_word_count": int,  # Word count of the text-to-speech content
  "youtube_categories": ["string"],  # List of YouTube categories
  "youtube_tags": ["string"],  # List of YouTube tags
  "youtube_channel": "string",  # Name of the YouTube channel
  "youtube_view_count": int,  # Number of views on the video
  "youtube_comment_count": int,  # Number of comments on the video
  "youtube_like_count": int,  # Number of likes on the video
  "youtube_channel_follower_count": int,  # Number of followers for the channel
  "youtube_upload_date": "string",  # Upload date in YYYYMMDD format
  "youtube_age_limit": int,  # Age limit for the video (0 if none)
  "content_metadata": {
    "title": "string",  # Generated title
    "description": "string",  # Generated description
    "characterList": [  # Full list of characters that appear in the video
      {
        "characterId": "string",
        "name": "string", # Descriptive name or real name of the character
        "description": "string" # Description that should allow a person or a model recognize them
      }
    ],
    "scenes": [
      {
        "sceneId": int,
        "title": "string",
        "timestamps": {
          "start_timestamp": "string",
          "end_timestamp": "string"
        },
        "cast": ["string"],  # Characters from characterList that appear in this specific scene 
        "activities": [  # List of activities happening in the scene
          {
            "description": "string",
            "timestamp": {
              "start_timestamp": "string",
              "end_timestamp": "string"
            }
          }
        ],
        "props": [  # List of objects / props that appear in the scene 
          {
            "name": "string",
            "timestamp": {
              "start_timestamp": "string",
              "end_timestamp": "string"
            }
          }
        ],
        "videoEditingDetails": [  # Editing work in the scene such as transitions or effects
          {
            "description": "string",
            "timestamps": {
              "start_timestamp": "string",
              "end_timestamp": "string"
            }
          }
        ],
        "mood": {  # General mood of the scene
          "description": "string",
          "keyMoments": [  # If mood transitions within the scene, we annotate a key moment
            {
              "timestamp": "string",
              "changeDescription": "string"
            }
          ]
        },
        "narrativeProgression": [  # How the story unfolds over time
          {
            "description": "string",
            "timestamp": "string"
          }
        ],
        "characterInteraction": [  # Describes which characters from Cast interact within the scene
          {
            "characters": ["string"],
            "description": "string"
          }
        ],
        "thematicElements": "string",  # Main ideas or messages in a story that give it deeper meaning beyond just the events that happen. 
        "contextualRelevance": "string",  # Analyzes if information, ideas, or actions are appropriate and useful for the particular circumstances at hand
        "dynamismScore": float, # Score [0,1] that measures the dynamism of the scene
        "audioVisualCorrelation": float  # Score [0,1] that measures the correlation between what we see and what we hear
      }
    ],
    "storylines": {  # Storyline and list of scenes that contributed to it
      "description": "string",
      "scenes": [int],
      "climax": {  # If applies, climax of the story
        "description": "string",
        "timestamp": "string"
      }
    },
    "qAndA": [  # Collection of five Q&A about the video that focus on specific timestamp question as well as overall video understanding
      {
        "question": "string",
        "answer": "string"
      }
    ],
    "trimmingSuggestions": [ # Overall suggestions that could help make the video more dynamic
      {
        "description": "string",  # Type of trimming and why
        "timestamps": {
          "start_timestamp": "string",
          "end_timestamp": "string"
        }
      }
    ],
    "fps": float  # Video frames per second
  },
  "text_to_speech": "string"  # Full text-to-speech content
  "timecoded_text_to_speech": [  # List of time-coded text segments with start and end timestamps
    {
      "start": "string",  # Start timestamp of the segment, e.g., "00:00:00.000"
      "end": "string",    # End timestamp of the segment, e.g., "00:00:04.546"
      "text": "string"    # Text content for the specific segment, e.g., "We're in West Bank, BC, in the heart of the reserve."
    },
    ...
  ]
}
```


## Dataset Creation

From an initial pool of 1.8M videos, we distilled a dynamic and diverse selection suitable to be meaningfully temporally annotated

<center>
  <img src="https://huggingface.co/datasets/HuggingFaceFV/images/resolve/main/dataset-creation.png" alt="Dataset Creation">
</center>


## License CC-By

The videos and transcripts provided are derived from [YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons). 

All the transcripts are part of a video shared under a CC-By license and, in accordance with that license, every YouTube channel is fully credited. The timecode-level metadata has been generated with Google’s Gemini API and structured with OpenAI’s GPT-4o.

While content under a free license can be lawfully reproduced in any setting, we recommend that this set be preferably used for open research. Along with the requirements of proper attribution of the license, we encourage full release of data sources used for training models, extensive open documentation and responsible use of the dataset.


## Considerations for Using the Data

### Social Impact of Dataset

With the release of this dataset we aim to make model training more accessible to the machine learning community at large.

While multiple open-weights models with strong performance have been publicly released in the past, more often than not these releases are not accompanied by the corresponding training dataset. This is unfortunate as the dataset specificities and characteristics have been demonstrated to have a very large impact and role in the performances of the models. As the creation of a high quality training dataset is a fundamental requirement to training an LLM capable of excelling at downstream tasks, with FineVideo we (a) not only make the dataset creation process more transparent, by documenting our entire processing setup, we also (b) help alleviate the costs of dataset curation, both in time and in compute, for model creators by publicly releasing our dataset with the community.

### Discussion of Biases

Efforts were made to minimize the amount of NSFW and toxic content present in the dataset by employing metadata and visual filters. However, there are still a significant number of videos present in the final dataset that could be considered toxic or contain harmful content. As FineVideo was sourced from diverse content creators from YouTube as a whole, any harmful biases typically present in it may be reproduced on our dataset.


## Additional Information

### Credits

Created by:

Miquel Farré, Andi Marafioti, Lewis Tunstall, Leandro Von Werra and Thomas Wolf


With the expertise and support of the 🤗 crew:

Abubakar Abid, Charles Bensimon, Eliott Coyac, Merve Enoyan, Hynek Kydlíček, Quentin Lhoest, Omar Sanseviero, Apolinário Passos, Guilherme Penedo, Bruna Trevelin, Ross Wightman


Thanks to:

Mara Lucien and Romann Weber for their inputs on narrative aspects and taxonomies.

Kavya Srinet and Francisco Massa for their inputs on video data loaders and multimodal LLMs.

Marc Pampols for the FineVideo promo video.

### Future Work

We plan to release the code for the data pipeline used to create FineVideo. In future iterations, we aim to expand the dataset's size and increase the range of annotated aspects.

### Opting out of FineVideo

In addition to selecting videos with permissive licenses, we are giving content creators the ability to have their videos removed from the dataset upon request. The process for submitting and enacting removal requests will keep evolving throughout the project as we receive feedback and build up more data governance tools.

If you have videos that include your personal data, you may use the following form to request its removal from the dataset submit [the following form](https://forms.gle/cdpapYnCqg4wWk5e7). We may follow up for additional information. We will then work on excluding the videos in the next iteration of FineVideo as we keep updating the dataset.


### Citation Information

```python
@misc{Farré2024FineVideo,
  title={FineVideo},
  author={Farré, Miquel and Marafioti, Andi and Tunstall, Lewis and Von Werra, Leandro and Wolf, Thomas},
  year={2024},
  howpublished={\url{https://huggingface.co/datasets/HuggingFaceFV/finevideo}},
}

```

## Terms of use for FineVideo

FineVideo dataset is a collection of over 43.000 YouTube videos. We ask that you read and acknowledge the following points before using the dataset:
  1. FineVideo is a collection of Creative Commons videos. Any use of all or part of the videos must abide by the terms of the original licenses, including attribution clauses when relevant. We facilitate this by providing provenance information for each data point.
  2. FineVideo is regularly updated to enact validated data removal requests. By clicking on "Access repository", you agree to update your own version of FineVideo to the most recent usable version specified by the maintainers in [the following thread](https://huggingface.co/datasets/HuggingFaceFV/finevideo/discussions/2). If you have questions about dataset versions and allowed uses, please also ask them in the dataset's [community discussions](https://huggingface.co/datasets/HuggingFaceFV/finevideo/discussions/3). We will also notify users via email when the latest usable version changes.
  3. To host, share, or otherwise provide access to FineVideo, you must include these Terms of Use.