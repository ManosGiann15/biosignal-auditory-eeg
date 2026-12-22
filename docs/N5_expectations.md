# N5 · Expectations table

In order to prevent any rationalization after the EEG results , once feature importance and classification results are inspected , the table below records a priori expectations tables across five canonical frequency bands which are : delta : 1-4 Hz , theta: 4-8 Hz , alpha : 8-13 Hz , beta : 13-30Hz , gamma : 30-45 Hz and the four recording channels : T7 , F8 ,Cz and P4 and the assignment comparisons prior to examining model outputs . Feature identifiers follow the project’s family\_\_location\_\_detail naming conversion defined in the feature dictionary (features.md) and directions ( higher , lower or unknown ) are specified relative to the first-listed condition in each comparison . Cells are marked ‘’ unknown’’ whenever prior literature does not support a clear direction for the specific rhythm of the electrode comparison combination .

Same table as data: [N5_expectations.csv](N5_expectations.csv)

## Native vs. Non-native

| rhythm | band_hz | electrode | feature_name | expected | rationale |
|---|---|---|---|---|---|
| delta | 1-4 | T7 | abspower__T7__delta | Unknown | Prior song studies note low-frequency differences, but direction at T7 is not unambiguous a priori. |
| delta | 1-4 | F8 | abspower__F8__delta | Unknown | No clear prior directional expectation for right-frontal delta power between native and non-native songs. |
| delta | 1-4 | Cz | abspower__Cz__delta | Unknown | Uncertain a priori expectation for central delta power between native and non-native songs. |
| delta | 1-4 | P4 | abspower__P4__delta | Unknown | No clear prior directional prediction for right-parietal delta power between native and non-native songs. |
| theta | 4-8 | T7 | abspower__T7__theta | Unknown | Left temporal lobe relates to language processing, but direction of theta difference is uncertain a priori. |
| theta | 4-8 | F8 | abspower__F8__theta | Unknown | Uncertain whether affective/attentional theta at F8 is higher or lower for native vs. non-native songs. |
| theta | 4-8 | Cz | abspower__Cz__theta | Unknown | No clear prior directional expectation for central theta power between native and non-native songs. |
| theta | 4-8 | P4 | abspower__P4__theta | Unknown | Uncertain a priori expectation for right-parietal theta power between native and non-native songs. |
| alpha | 8-13 | T7 | relpower__T7__alpha | Unknown | No clear prior directional expectation for relative alpha at T7 between native and non-native songs. |
| alpha | 8-13 | F8 | relpower__F8__alpha | Unknown | Uncertain a priori expectation for right-frontal relative alpha between native and non-native songs. |
| alpha | 8-13 | Cz | relpower__Cz__alpha | Unknown | No clear prior directional prediction for central relative alpha between native and non-native songs. |
| alpha | 8-13 | P4 | relpower__P4__alpha | Unknown | Uncertain a priori expectation for right-parietal relative alpha between native and non-native songs. |
| beta | 13-30 | T7 | abspower__T7__beta | Unknown | No clear prior directional expectation for left-temporal beta power between native and non-native songs. |
| beta | 13-30 | F8 | abspower__F8__beta | Unknown | Uncertain a priori expectation for right-frontal beta power between native and non-native songs. |
| beta | 13-30 | Cz | abspower__Cz__beta | Unknown | No clear prior directional prediction for central beta power between native and non-native songs. |
| beta | 13-30 | P4 | abspower__P4__beta | Unknown | Uncertain a priori expectation for right-parietal beta power between native and non-native songs. |
| gamma | 30-45 | T7 | abspower__T7__gamma | Unknown | Prior song studies report gamma sensitivity to language familiarity, but direction at T7 is uncertain a priori. |
| gamma | 30-45 | F8 | abspower__F8__gamma | Unknown | Uncertain a priori expectation for right-frontal gamma power between native and non-native songs. |
| gamma | 30-45 | Cz | abspower__Cz__gamma | Unknown | No clear prior directional prediction for central gamma power between native and non-native songs. |
| gamma | 30-45 | P4 | abspower__P4__gamma | Unknown | Uncertain a priori direction for right-parietal gamma power between native and non-native songs. |

## In-ear vs. Bone

| rhythm | band_hz | electrode | feature_name | expected | rationale |
|---|---|---|---|---|---|
| delta | 1-4 | T7 | abspower__T7__delta | Unknown | No clear prior directional expectation at T7 for delta power between in-ear and bone. |
| delta | 1-4 | F8 | abspower__F8__delta | Unknown | No clear prior directional expectation at F8 for delta power across conduction modes. |
| delta | 1-4 | Cz | abspower__Cz__delta | Unknown | Unclear a priori direction at vertex Cz for delta band power between air and bone delivery. |
| delta | 1-4 | P4 | abspower__P4__delta | Unknown | No clear prior expectation at P4 for delta power differences between in-ear and bone stimulation. |
| theta | 4-8 | T7 | abspower__T7__theta | Unknown | Uncertain a priori direction for left-temporal theta power across conduction pathways. |
| theta | 4-8 | F8 | abspower__F8__theta | Unknown | No clear prior expectation for right-frontal theta power between in-ear and bone conduction. |
| theta | 4-8 | Cz | abspower__Cz__theta | Unknown | Uncertain direction for central theta power across conduction modes. |
| theta | 4-8 | P4 | abspower__P4__theta | Unknown | No clear prior expectation for right-parietal theta power between in-ear and bone stimulation. |
| alpha | 8-13 | T7 | relpower__T7__alpha | Unknown | Unclear a priori direction for relative alpha power at T7 between in-ear and bone delivery. |
| alpha | 8-13 | F8 | relpower__F8__alpha | Unknown | Uncertain a priori direction for relative alpha power at F8 across conduction modes. |
| alpha | 8-13 | Cz | relpower__Cz__alpha | Unknown | No clear prior directional prediction for central relative alpha power between conduction methods. |
| alpha | 8-13 | P4 | relpower__P4__alpha | Unknown | Uncertain a priori direction for right-parietal relative alpha power across conduction modes. |
| beta | 13-30 | T7 | abspower__T7__beta | Higher | In-ear delivery preserves higher-frequency acoustic detail better than low-pass skull transmission. |
| beta | 13-30 | F8 | abspower__F8__beta | Unknown | No clear prior directional expectation for right-frontal beta power between conduction methods. |
| beta | 13-30 | Cz | abspower__Cz__beta | Higher | Greater preservation of higher-frequency spectral energy under air/in-ear stimulation versus bone conduction. |
| beta | 13-30 | P4 | abspower__P4__beta | Unknown | Unclear prior expectation for right-parietal beta power between in-ear and bone conduction. |
| gamma | 30-45 | T7 | abspower__T7__gamma | Higher | Cranial bone attenuates high frequencies more strongly than air/in-ear stimulation. |
| gamma | 30-45 | F8 | abspower__F8__gamma | Unknown | Uncertain a priori expectation for right-frontal gamma power across conduction modes. |
| gamma | 30-45 | Cz | abspower__Cz__gamma | Unknown | No clear prior directional prediction for vertex gamma power between conduction conditions. |
| gamma | 30-45 | P4 | abspower__P4__gamma | Unknown | Uncertain a priori direction for right-parietal gamma power across conduction modes. |

## Neutral vs. Vocal

| rhythm | band_hz | electrode | feature_name | expected | rationale |
|---|---|---|---|---|---|
| delta | 1-4 | T7 | abspower__T7__delta | Unknown | No clear prior expectation for left-temporal delta power between neutral and vocal music. |
| delta | 1-4 | F8 | abspower__F8__delta | Unknown | Uncertain a priori direction for right-frontal delta power between neutral and vocal tracks. |
| delta | 1-4 | Cz | abspower__Cz__delta | Unknown | No clear prior expectation for central delta power across neutral versus vocal music. |
| delta | 1-4 | P4 | abspower__P4__delta | Unknown | Uncertain a priori direction for right-parietal delta power between neutral and vocal music. |
| theta | 4-8 | T7 | abspower__T7__theta | Unknown | Uncertain whether left-temporal theta is higher or lower for neutral versus vocal music. |
| theta | 4-8 | F8 | abspower__F8__theta | Lower | Calmer/neutral listening typically involves lower affective/attentional engagement than engaging vocal music. |
| theta | 4-8 | Cz | abspower__Cz__theta | Unknown | No clear prior directional prediction for central theta power between neutral and vocal music. |
| theta | 4-8 | P4 | abspower__P4__theta | Unknown | Uncertain a priori expectation for right-parietal theta power across neutral and vocal music. |
| alpha | 8-13 | T7 | relpower__T7__alpha | Unknown | Unclear whether temporal relative alpha differs consistently in a fixed direction across music types. |
| alpha | 8-13 | F8 | relpower__F8__alpha | Higher | Relaxing/neutral music is frequently associated with higher alpha power and lower cognitive/lyrical load. |
| alpha | 8-13 | Cz | relpower__Cz__alpha | Unknown | No clear prior expectation for central relative alpha between neutral and vocal music. |
| alpha | 8-13 | P4 | relpower__P4__alpha | Higher | Relaxed/neutral auditory states often show elevated alpha synchronization and reduced task/linguistic load. |
| beta | 13-30 | T7 | abspower__T7__beta | Unknown | Uncertain a priori expectation for left-temporal beta power between neutral and vocal music. |
| beta | 13-30 | F8 | abspower__F8__beta | Unknown | No clear prior directional expectation for right-frontal beta power across music types. |
| beta | 13-30 | Cz | abspower__Cz__beta | Unknown | Uncertain a priori direction for central beta power between neutral and vocal music. |
| beta | 13-30 | P4 | abspower__P4__beta | Unknown | No clear prior expectation for right-parietal beta power between neutral and vocal tracks. |
| gamma | 30-45 | T7 | abspower__T7__gamma | Unknown | Uncertain a priori direction for left-temporal gamma power across neutral and vocal music. |
| gamma | 30-45 | F8 | abspower__F8__gamma | Unknown | No clear prior expectation for right-frontal gamma power between neutral and vocal music. |
| gamma | 30-45 | Cz | abspower__Cz__gamma | Unknown | Uncertain a priori expectation for central gamma power between neutral and vocal music. |
| gamma | 30-45 | P4 | abspower__P4__gamma | Unknown | No clear prior directional prediction for right-parietal gamma power across music types. |
