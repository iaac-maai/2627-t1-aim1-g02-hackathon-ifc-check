# 2627-t1-aim1-g02-hackathon-ifc-check: BIM Element Checker

AI Methods I hackathon · IAAC MaAI 2026/27 · 16 to 20 November 2026
Faculty: Salvador Cantuarias Brañes and Serjoscha Düring

![IFC Check: a stair from IFCNet analysed in the app](04_final/screenshots/app_demo.gif)

*A real result from the app. A stair from IFCNet (a class the model never saw in training) is uploaded as an `.ifc` file. The 3D views show the element's own geometry (**Model**), the 256 points the model rebuilds from 32 numbers (**Rebuild**), both on top of each other (**Overlay**), and where the rebuild misses (**Where it fails**, red = far off). The rebuild is far from the stair, so the score is 2.2 × the threshold and the verdict is **Unusual**. On the right are the 5 most similar elements in the gallery.*

## The idea

A BIM coordinator checks a model before handover. Our autoencoder learned what 18 common types of BIM elements look like (IFCNet). It flags elements that look unusual (anomaly detection) and finds similar elements (latent space). It reads the **IFC geometry itself**: each element becomes a graph of 1,024 surface points, each linked to its 16 nearest points. The IFC class, name and properties are never given to the model.

![IFC elements as graphs](01_autoencoder/figures/ifc_03_graphs.png)

*Six IFC elements as the model sees them: 1,024 points (nodes) and 16,384 links (edges) each. Doors and walls are flat panels; stairs and railings, the two classes we hide during training, are long and thin.*

We built it three ways and compared them (see [`01_autoencoder/CONCLUSION.md`](01_autoencoder/CONCLUSION.md)):

| Input | Model | Anomaly ROC AUC |
|---|---|---|
| 2D renders of the element | convolutional autoencoder | 0.89 |
| 3D point cloud | PointNet autoencoder | 0.59 |
| **IFC geometry as a graph** | **graph (GCN) autoencoder** | 0.53 |

The model server uses the **graph model**, because it reads the IFC file itself instead of a picture of it. It is our first version and still the weakest on the numbers; the 2D model stays on Hugging Face as the best-scoring reference.

## The app in a few screens

**1. Pick an element.** Upload your own `.ifc` element, or take one from the shelf: real IFCNet elements, one per class. The ones tagged *Never seen* (stairs, railings) were hidden from the model during training.

![The example shelf](04_final/screenshots/app_shelf.png)

**2. Read the result.** The verdict card shows the score against the threshold (the gauge and the ratio 2.22 ×). The stage shows the element's real IFC geometry with the points the model sees. On the right are the 5 most similar gallery elements by embedding: the first one is the same file (it is in the gallery), the next ones are tall, narrow shapes from other classes.

![A result: Unusual verdict, the IFC element in 3D and the 5 most similar elements](04_final/screenshots/app_result_model.png)

**3. Saved results.** Every analysis is stored in the D1 database behind the password, so the team sees the same history after a reload.

![The saved history](04_final/screenshots/app_history.png)

**4. Whole-model check.** A small house we modelled in Revit, split into its 56 elements, each scored by the same model. Sanitary elements and furniture score highest; none crosses the threshold (see *Limitations* in [`04_final/README.md`](04_final/README.md)).

![The house view](04_final/screenshots/app_house.png)

*Screenshots taken on 28 November 2026 from the app run locally with `wrangler pages dev` (same code, same Render model server; the history is the local D1 copy).*

## How it works

![System diagram](04_final/diagrams/system.png)

*The browser only talks to Cloudflare. A Pages Function checks the password, sends the `.ifc` file to our model server on Render, saves the answer in D1, and compares the returned embedding with the gallery to find the 5 most similar elements. The model itself is downloaded from Hugging Face when the server starts.*

1. **Read the IFC.** The server opens the element with IfcOpenShell and samples 1,024 points on its surface, scaled to a unit sphere.
2. **Build a graph.** Each point is linked to its 16 nearest points.
3. **Compress and rebuild.** The GCN autoencoder turns the graph into 32 numbers and rebuilds the points from them.
4. **Compare.** The score is the Chamfer distance between the input and the rebuild. Above the threshold, the element is *Unusual*. The 32 numbers are also the element's shape vector for the similarity search.

More diagrams (user flow, sequence) and the proofs are in [`04_final/`](04_final/README.md).

## The model

### The network

![GCN autoencoder: from an IFC element to a score and a shape vector](01_autoencoder/figures/gcn_00_network.png)

*An IFC element becomes a kNN graph. Three graph convolutions (GCNConv) mix each point with its neighbours, mean pooling turns the graph into one vector, and a linear layer gives the **32-number latent vector**. An MLP decoder rebuilds 1,024 points from it. The gap between input and rebuild is the **anomaly score**; the latent vector is the **shape vector** for similarity. 1.75 M parameters, exported to ONNX.*

### Training of the deployed GCN

![Training and validation loss per epoch](01_autoencoder/figures/gcn_01_training.png)

*30 epochs on a laptop CPU, 4,434 elements from the 18 normal classes. Training and validation loss stay together (no overfitting) and are still falling slowly at the end, so longer training could help. The server uses the checkpoint with the lowest validation loss (epoch 29).*

### All our models compared

![All models compared](01_autoencoder/figures/summary_all_models.png)

*Same task for every model: train on 18 normal classes, then find the unseen stairs and railings. The 2D image models (blue, orange) are clearly best: conv_64 reaches AUC 0.89 and P@5 0.53. The GCN (yellow) is the weakest.*

**Why we deployed the GCN anyway.** The 2D model needs rendered pictures of the element, so a user would first have to render their IFC file in the same way as IFCNet did. The GCN reads the `.ifc` file directly, which is what a BIM tool must do. We chose the input that fits the use case and report its weaker numbers honestly; the 2D model stays on Hugging Face as the reference.

### How well the GCN performs

![Score histogram of normal vs unusual elements, and ROC curve](01_autoencoder/figures/gcn_02_scores.png)

*Left: anomaly scores of 2,235 normal test elements (blue) and 143 unseen stairs and railings (orange), with the threshold (dashed). The two distributions overlap almost completely, and many stairs and railings score lower than normal elements. Right: the ROC curve stays close to the diagonal: **AUC 0.53, near chance**. At the threshold, the model catches 22 % of the unusual elements and raises a false alarm on 5 % of the normal ones.*

![Query elements and their 5 most similar elements](01_autoencoder/figures/gcn_03_similarity.png)

*Similarity search on the test set: each row is a query and its 5 nearest elements by latent vector. Neighbours share the overall proportions (tall and thin, flat, bent) more than the IFC class. **P@5 = 0.39** (share of the 5 neighbours with the same class), only just above comparing raw coordinates (0.38); chance is 0.06.*

Full model card, with reconstructions: [Hugging Face, hackathon-team2-ifcnet-gcn](https://huggingface.co/iaac-maai/hackathon-team2-ifcnet-gcn). The figures are made by [`make_gcn_figures.py`](01_autoencoder/src/make_gcn_figures.py) and [`make_gcn_diagram.py`](01_autoencoder/src/make_gcn_diagram.py) from the saved checkpoint (no training).

## Links
| Part | Link |
|---|---|
| Model server on Render (graph model) | https://hackathon-team2-ifcnet.onrender.com |
| Graph model on Hugging Face | https://huggingface.co/iaac-maai/hackathon-team2-ifcnet-gcn |
| 2D model on Hugging Face (Monday) | https://huggingface.co/iaac-maai/hackathon-team2-ifcnet-ae |
| App on Cloudflare (password) | https://hackathon-ifc-app.pages.dev |
| Call the API from a notebook | [`02_model_server/call_api.ipynb`](02_model_server/call_api.ipynb) |
| **Final submission (use case, diagrams, proofs, limitations)** | [`04_final/README.md`](04_final/README.md) |
| Impulse-talk slides | see `impulse/LINK.md` |

## Team
- Bars Babila
- Samiha Abeda Nur
- Emmanuel Marquez
- Karthikeyan Saravanan

## Where we stand

- **Clear:** Our app works end to end on real IFC geometry. You upload one element, a graph autoencoder on Render gives a score and a Normal / Unusual verdict, the website finds the 5 most similar elements, and the result is saved in D1 behind a password.
- **Unclear:** Whether the score really means "unusual". On unseen stairs and railings the AUC is only 0.53, close to chance, and similar shapes are often from another IFC class (P@5 0.39). The score seems to measure how complex an element is more than how unusual it is. Our 2D image model scores much better (AUC 0.89), but it cannot read the IFC file directly.
- **Next:** A stronger graph encoder (for example EdgeConv) and longer GPU training, keeping the real size of the element, and splitting a whole building model into elements, so an architect can check a full project instead of one element per file.

## Repository structure
```
├── 01_autoencoder/       # Monday: data, notebooks (2D, point cloud, IFC graph), models, results
├── 02_model_server/      # Tuesday: Gradio server for the graph model (see its README)
├── 03_app/               # Wednesday-Thursday: Cloudflare Pages app (password, D1, similarity, 3D, house view)
├── 04_final/             # Friday: final README, diagrams, screenshots, proofs
├── experiments/          # side tests (three.js renders vs IFCNet renders)
├── impulse/LINK.md       # impulse-talk slides
├── data/                 # downloaded data, not on GitHub
├── render.yaml           # Render Blueprint for the model server
├── .gitignore
├── LICENSE
└── README.md
```

## Setup (everyone, once)
Clone **outside** the course folder, then in the VS Code terminal:

```
conda create -n hackathon python=3.12 -y
conda activate hackathon
pip install -r 01_autoencoder/requirements.txt
pip install ipykernel
```

Download the data (not on GitHub). 2D renders (about 450 MB):

```
curl -L -o data/IFCNetCorePng.zip https://ifcnet.e3d.rwth-aachen.de/IFCNetCorePng.zip
tar -xf data/IFCNetCorePng.zip -C data
```

IFC files for the graph model (unzip so that the folder is `data/IFCNetCoreIFC/`):

```
curl -L -o data/IFCNetCoreIFC.zip https://ifcnet.e3d.rwth-aachen.de/IFCNetCoreIFC.zip
tar -xf data/IFCNetCoreIFC.zip -C data
```

Open a notebook in `01_autoencoder/notebook/` and pick the **hackathon** kernel (top right). To run the model server, see [`02_model_server/README.md`](02_model_server/README.md).

**Rules:** never commit data, `.onnx`, `.pt` or tokens. `git pull` before you start.

## AI usage disclosure
| | |
|---|---|
| **Tools** | Claude (chat) and Claude Code (in VS Code) |
| **Why** | To write and debug code, get recommendations for the ML pipeline, build the app's design and code, and structure the documentation. |
| **Where** | Monday: data preparation, model development and training, anomaly detection, model export and validation, and project documentation. Tuesday: IFC-to-graph pipeline, graph autoencoder, ONNX export, model server and deployment on Render, Hugging Face model card, and documentation. Wednesday–Thursday: assistance with app development and design, pipeline suggestions, implementation steps, error review and server setup steps, documentation, and proofs. |
| **How** | The AI proposed code and options; we decided what to keep. We accepted most of the code, changed timeouts and texts after testing, paused user accounts, and rejected a faster password hash that the AI suggested because it would weaken security. |


**Lessons learned:**
- **A model can "work" and still learn nothing.** Our first autoencoder ended with a Sigmoid and collapsed to a blank image (validation error stuck at 0.034). Most pixels are black, so predicting "all black" is already a good guess. A linear output fixed it. Lesson: always look at the reconstructions, not only the loss number.
- **The metric must fit the problem.** With plain reconstruction error, the thin anomalies (stairs, railings) scored as *more normal* than the normal objects (AUC below 0.5), because a small object has few bright pixels to get wrong. Dividing the error by the object's size made the score fair (AUC 0.89). Lesson: understand what a number is really measuring before trusting it.
- **Bigger is not always better.** The convolutional models beat the dense ones with 7 to 22 times fewer parameters, because they look at neighbouring pixels the way a shape needs to be read. And a bigger latent (64 vs 16) made reconstructions much better but barely improved anomaly detection, since it also reconstructed the unseen classes better.
- **Good reconstruction does not mean good similarity.** Our best model finds same-class neighbours only slightly better than comparing raw pixels (0.53 vs 0.50). The autoencoder learned shape, not IFC class. A baseline showed us this; without it we would have overstated the result.
- **Split by object, not by image.** Each object has several views. Splitting by image would put views of the same object in train and test and make the results look better than they are.
- **Accuracy hides false alarms.** Because anomalies are only 6% of the test set, precision stayed low (0.47) even with a decent AUC. Lesson: report precision and recall together with AUC, and say what a false alarm costs the user.
- **Closer to the real data is not automatically better.** Working on the IFC geometry (point cloud, graph) is what a BIM tool needs, but our 3D models scored lower than the 2D one (AUC about 0.6 vs 0.89). Their reconstruction error mostly measures how *complex* an element is, not how *unusual*. Their latent space works better than their reconstruction error.
- **A server is more than the model.** Some IFC files crash the geometry engine, so the conversion runs in a separate worker process; the model is downloaded from Hugging Face because model files are not in git; and starting that worker once instead of per request cut a prediction on Render from about 40 seconds to a few seconds.
- **Reproducibility.** Same seed and same split for every setup, cached data and saved checkpoints, and a check that ONNX gives the same output as PyTorch so the server behaves like the notebook.
- **AI suggestions need checking against the rules.** One suggestion fixed a technical limit by making the password hash weaker. It worked, but it went against the course's security advice, so we dropped it. Lesson: ask what a "fix" costs, not only whether it works.
- **Next time:** train longer (losses were still falling at 30 epochs), use more than one seed, a stronger graph encoder, and pick the best model using validation only, keeping the test set for the very end.

## Licence
Code: MIT. Data: IFCNet (Emunds et al. 2021, arXiv 2106.09712), no licence stated, used for non-commercial academic coursework only and not re-uploaded.