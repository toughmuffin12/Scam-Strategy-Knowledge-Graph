# Exploratory Stage 1 subgraph representation learning

Input exclusively: 625 Stage 1 PyG graphs and index references from strategy_subgraph_exploration_v2. No Stage 2–4 semantics, mappings, outcomes, or LLM calls.

## Methods

Semantic pooling concatenates mean original node-description embeddings and mean original predicate embeddings; it ignores topology. GINE uses original node and predicate embeddings plus node class, event status, and edge relation-category embeddings. Training uses two lightly masked/noisy feature views, with topology and directed edge_index unchanged; symmetric in-batch InfoNCE. A fixed 500/125 report split keeps all overlapping subgraphs from a report in one split. The encoder trains only on 2-hop subgraphs from the 500 training reports; clustering is exploratory and transductive, not a held-out performance evaluation.

## Cluster findings

K was selected from 4–12 by cosine silhouette on a deterministic sample. Silhouettes are low to modest; clusters should be interpreted as exploratory organization, not discovered validated strategies. GINE separates representations more than semantic pooling by this proxy, but the patterns may still reflect repeated actors/topics, relation density, or extraction style. Human narrative review is needed before naming strategy patterns.

### event_centered_1hop_pool: k=5; silhouette scores {'4': 0.054368793964385986, '5': 0.06274869292974472, '6': 0.05607231706380844, '7': 0.05697697773575783, '8': 0.05854974687099457, '9': 0.030112413689494133, '10': 0.034031618386507034, '11': 0.02119859866797924, '12': 0.026756025850772858}

| Cluster | Subgraphs | Distinct reports | Mean nodes | Mean edges |
|---:|---:|---:|---:|---:|
| 0 | 1322 | 238 | 6.1 | 8.6 |
| 1 | 2091 | 387 | 5.8 | 8.7 |
| 2 | 2237 | 268 | 5.7 | 8.6 |
| 3 | 1494 | 386 | 4.8 | 5.4 |
| 4 | 1655 | 325 | 6.2 | 8.9 |

### event_centered_1hop_gine: k=11; silhouette scores {'4': 0.14377126097679138, '5': 0.155232235789299, '6': 0.1660359650850296, '7': 0.18992304801940918, '8': 0.20420891046524048, '9': 0.22128926217556, '10': 0.2402310073375702, '11': 0.25359439849853516, '12': 0.2523731589317322}

| Cluster | Subgraphs | Distinct reports | Mean nodes | Mean edges |
|---:|---:|---:|---:|---:|
| 0 | 582 | 258 | 5.7 | 7.3 |
| 1 | 1252 | 401 | 5.4 | 7.7 |
| 2 | 775 | 325 | 5.6 | 8.3 |
| 3 | 599 | 278 | 6.8 | 8.4 |
| 4 | 1055 | 397 | 6.6 | 10.3 |
| 5 | 610 | 104 | 6.8 | 9.4 |
| 6 | 496 | 266 | 3.3 | 2.4 |
| 7 | 825 | 336 | 6.7 | 10.3 |
| 8 | 826 | 331 | 5.9 | 8.6 |
| 9 | 1096 | 377 | 5.7 | 9.0 |
| 10 | 683 | 304 | 4.1 | 4.3 |

#### Cluster 0 representative — report 321948
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c0.png)
Evidence excerpts: “I online searched for usps change of address”; “this site hadn't informed me of any charges that would be accrued”; “as I've experienced at the usps website”; “I online searched for usps change of address”; “the website I was directed to”; “I online searched”; “for usps change of address”; “I was directed to”

#### Cluster 1 representative — report 304840
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c1.png)
Evidence excerpts: “Nicole Himler is writing me under skype”; “All Grown Up Inc., a 501(c) 3 more lovingly referred to as AGU”; “Nicole Himler, 2:51 PM Our goal is to always have the capacity, competence and flexibility to meet our clients' needs, whatever they may be.”; “Here are some interesting facts we think you'd like to know about the job and our company:”; “Our goal is to always have the capacity, competence and flexibility to meet our clients' needs, whatever they may be.”; “The company is now going into a work from home job”; “Nicole Himler, 2:51 PM Our goal is to always have the capacity, competence and flexibility to meet our clients' needs, whatever they may be.”; “Our goal”

#### Cluster 2 representative — report 214312
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c2.png)
Evidence excerpts: “When I said we would pick her up”; “Sasha was available for purchase.”; “When I said we would pick her up”; “When I said we would pick her up”; “pick her up”; “When I said we would pick her up”; “we would pick her up”; “pick her up”

#### Cluster 3 representative — report 272425
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c3.png)
Evidence excerpts: “I went so far as to provide some basic contact and personal information”; “allegedly" by a cousin of my wife (Baptist Preacher)”; “was connected to the scammer”; “through FB Messenger was connected”; “I followed through with the contact process "he" advised”; “through FB Messenger was connected to the scammer”; “I followed through”; “the contact process "he" advised”

#### Cluster 4 representative — report 317886
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c4.png)
Evidence excerpts: “called me with a job”; “Direct Staffing Services called me with a job”; “they needed a CSM certification”; “https://www.courseinfotech.com/product/scrum-master-certification-premium-package/”; “called me with a job”; “they needed a CSM certification”; “They told me to get it online at a link they sent.”; “They told me to get it online”

#### Cluster 5 representative — report 278603
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c5.png)
Evidence excerpts: “I got a letter”; “I got a letter from Publisher's Clearinghouse w/a check”; “w/a check for $9498.95 drawn on check from WA”; “The letter is signed by Debra Holland, Executive VP Publishers Clearinghouse.”; “speak to Mr. Gary Anderson who would make arrangements for payment”; “The return address is PO Box 5004, Burlington Ontario  l7r 3y8”; “and speak to Mr. Gary Anderson”; “Mr. Gary Anderson who would make arrangements for payment”

#### Cluster 6 representative — report 273634
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c6.png)
Evidence excerpts: “i have already get the benefit from them”; “It is a Global Green-Grant Fund”; “gives out money to help both the young, old,  retired, employee, unemployed, workers and all citizens of the state”; “to maintain good standard of living and eradicate poverty also to set up a business and for buying houses”; “It is a Global Green-Grant Fund that gives out money”; “gives out money to help both the young, old,  retired, employee, unemployed, workers and all citizens of the state”

#### Cluster 7 representative — report 217526
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c7.png)
Evidence excerpts: “I was trying to order new bathing suits.”; “I received a notification from my card that the transaction went through.”; “I proceeded to the check out and submitted my information, but it said the billing zip code didn't match my card.”; “I received a notification from my card that the transaction went through.”; “I received a notification from my card that the transaction went through.”; “But I tried once more.”; “It did the same thing.”; “I received a notification from my card”

#### Cluster 8 representative — report 270513
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c8.png)
Evidence excerpts: “I told them I never heard of the card nor do I owe any funds”; “if I pay them today”; “I never had a card from whom she said”; “I told them I never heard of the card nor do I owe any funds”; “if I pay them today 2323.00 they would settle the debt”; “I told them I never heard of the card nor do I owe any funds”; “she said that they was going to put a 10yr judgement against me they were going to freeze my bank account put liens on all my properties and garnish my wages”; “if I pay them today”

#### Cluster 9 representative — report 248992
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c9.png)
Evidence excerpts: “The talked me into given my my personal information to them”; “Alan Martin has call me over 100 times now.”; “Alan Martin has call me over 100 times now.”; “I had to block his number.”; “Alan Martin has call me”; “call me”; “Alan Martin has call me over 100 times now.”; “I had to block”

#### Cluster 10 representative — report 291845
![Representative subgraph](representative_subgraphs\event_centered_1hop_gine_c10.png)
Evidence excerpts: “The letter and return envelope they supply are very professional looking”; “The letter and return envelope they supply are very professional looking”; “they look just like government forms”; “the state (Colorado)”; “or federal government”; “The letter and return envelope they supply are very professional looking, they look just like government forms.”; “they have nothing to do with the state (Colorado) or federal government”; “The letter and return envelope they supply are very professional looking”

### event_centered_2hop_pool: k=5; silhouette scores {'4': 0.061510488390922546, '5': 0.07002623379230499, '6': 0.062036048620939255, '7': 0.0628470927476883, '8': 0.045376282185316086, '9': 0.03693106770515442, '10': 0.025859413668513298, '11': 0.024609887972474098, '12': 0.01924538053572178}

| Cluster | Subgraphs | Distinct reports | Mean nodes | Mean edges |
|---:|---:|---:|---:|---:|
| 0 | 1409 | 209 | 8.7 | 15.4 |
| 1 | 1913 | 329 | 8.6 | 15.7 |
| 2 | 1807 | 288 | 8.9 | 15.7 |
| 3 | 2239 | 248 | 8.3 | 15.2 |
| 4 | 1431 | 357 | 5.9 | 7.7 |

### event_centered_2hop_gine: k=12; silhouette scores {'4': 0.0996953472495079, '5': 0.10514374077320099, '6': 0.11854109913110733, '7': 0.12957392632961273, '8': 0.14041973650455475, '9': 0.15083163976669312, '10': 0.15153439342975616, '11': 0.16671274602413177, '12': 0.17918573319911957}

| Cluster | Subgraphs | Distinct reports | Mean nodes | Mean edges |
|---:|---:|---:|---:|---:|
| 0 | 797 | 221 | 9.2 | 16.0 |
| 1 | 762 | 224 | 9.1 | 17.4 |
| 2 | 376 | 219 | 3.2 | 2.4 |
| 3 | 736 | 201 | 7.8 | 12.3 |
| 4 | 491 | 255 | 3.1 | 2.2 |
| 5 | 1004 | 291 | 9.3 | 17.4 |
| 6 | 829 | 295 | 6.7 | 10.4 |
| 7 | 914 | 234 | 10.3 | 19.7 |
| 8 | 875 | 299 | 7.5 | 13.1 |
| 9 | 661 | 215 | 9.5 | 16.6 |
| 10 | 593 | 190 | 7.8 | 12.2 |
| 11 | 761 | 211 | 9.4 | 18.9 |

#### Cluster 0 representative — report 305721
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c0.png)
Evidence excerpts: “I am new to USA.”; “I report this to Police”; “he sent me to apple store”; “someone bought Apple product with InStore purchase physically from Apple Store”; “someone bought Apple product with InStore purchase physically from Apple Store”; “When I report this to Police at ********** and *****”; “they told me it a common scam where Apple's gift card is used to rob the people.”; “I report the issue within 1 hr of this”

#### Cluster 1 representative — report 216475
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c1.png)
Evidence excerpts: “I applied to jobs on Indeed”; “I applied to Trinity Advancement Group for employment.”; “the initial person who gave me the interview”; “I applied to Trinity Advancement Group for employment.”; “They was offering $16-22 an hour for Front desk/security for the position I applied for.”; “Went in person”; “the initial person who gave me the interview”; “on the spot they said I was hired”

#### Cluster 2 representative — report 229184
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c2.png)
Evidence excerpts: “I've called them”; “I haven't had a timeshare in numerous of years”; “I haven't had a timeshare in numerous of years”; “I haven't had”; “a timeshare”

#### Cluster 3 representative — report 278603
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c3.png)
Evidence excerpts: “I got a letter”; “I got a letter from Publisher's Clearinghouse w/a check”; “w/a check for $9498.95 drawn on check from WA”; “The letter is signed by Debra Holland, Executive VP Publishers Clearinghouse.”; “contact their branch office immediately”; “The return address is PO Box 5004, Burlington Ontario  l7r 3y8”; “The letter said I was to contact their branch office immediately”; “The letter said”

#### Cluster 4 representative — report 273634
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c4.png)
Evidence excerpts: “i have already get the benefit from them”; “It is a Global Green-Grant Fund”; “gives out money to help both the young, old,  retired, employee, unemployed, workers and all citizens of the state”; “to maintain good standard of living and eradicate poverty also to set up a business and for buying houses”; “It is a Global Green-Grant Fund that gives out money”; “gives out money to help both the young, old,  retired, employee, unemployed, workers and all citizens of the state”

#### Cluster 5 representative — report 273201
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c5.png)
Evidence excerpts: “When I first started using their app”; “continuing to purchase from them”; “my account has been flagged for excessive refunds”; “a real customer service rep”; “Now I have been told that my account has been flagged for excessive refunds and I will be put back in good standing by continuing to purchase from them.”; “my account has been flagged for excessive refunds”; “I will be put back in good standing by continuing to purchase from them”; “by continuing to purchase from them”

#### Cluster 6 representative — report 215294
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c6.png)
Evidence excerpts: “We accepted and paid him cash.”; “the man (supposedly named Sonny Marks)”; “offered seal coating service for our driveway”; “He then told us that it really needed a second coat and could do it for $50 more.”; “it really needed a second coat and could do it for $50 more”; “We accepted and paid him cash.”; “He then told us”; “it really needed a second coat”

#### Cluster 7 representative — report 231090
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c7.png)
Evidence excerpts: “I contacted Easyhomeownership.net”; “I contacted Easyhomeownership.net”; “the representative told me”; “I also contacted Lexington Law about the program”; “contact any of the homeowners on the listing”; “or that I would actually be working with them to repair my credit, so then they would have to contact the homeowners”; “So I asked how they could guarantee that I would be able to rent a home if I go through the program”; “the representative told me that they could not”

#### Cluster 8 representative — report 256435
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c8.png)
Evidence excerpts: “I am in the process of looking for an apartment”; “I saw an ad on Craig's List”; “this listing”; “I saw an ad on Craig's List for a listing”; “I saw an ad on Craig's List for a listing and answered it”; “I saw an ad”; “an ad on Craig's List for a listing”; “on Craig's List”

#### Cluster 9 representative — report 273578
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c9.png)
Evidence excerpts: “I've gotten tons of phone calls for months”; “there are several different locations with name variations; so I can't tell which one it actually is”; “I told the first person to put me on the Do Not Call list. She was polite”; “The second person I talked to kept repeating herself”; “be placed on the Do Not Call list”; “they work for "government programs" to help you get loan forgiveness”; “help you get loan forgiveness”; “I've spoken to someone twice.”

#### Cluster 10 representative — report 264819
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c10.png)
Evidence excerpts: “I took a "payday" loan”; “I took a "payday" loan from True Payday loan”; “I filed for a consumer proposal”; “I took a "payday" loan from True Payday loan”; “found myself in financial difficulty”; “therefore I filed for a consumer proposal”; “I took a "payday" loan”; “from True Payday loan”

#### Cluster 11 representative — report 230309
![Representative subgraph](representative_subgraphs\event_centered_2hop_gine_c11.png)
Evidence excerpts: “Me wanting to pay the bill went ahead and paid it”; “They said i owed a bill with Check n go”; “they said they needed 800.00 by the end of the day”; “I explained i could not do that either”; “they said i had to pay 300 by with in a week”; “i had to pay 300”; “Me wanting to pay the bill went ahead and paid it”; “found out they are fraud and its a scam”

## Category metadata and limits

No scam-category or outcome labels were available in the Stage 1 graph-only input, so distributions are not reported. Report IDs, narrative hashes, stage-1 node/edge evidence, and graph statuses remain attached to representatives. Representative evidence uses exact excerpts already recorded in original Stage 1 graph evidence fields; the full narrative was not loaded into this analysis.
