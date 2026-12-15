# Hypergraph Organized Neural Fields

To predict velocity at one point downstream of a wind farm, a model needs the turbine layout, the surrounding flow domain and the operating conditions. A second point in the same farm can depend on many of the same turbines in different proportions. HONF learns **which original records to read together** and **how their contributions change with the query location**.

The same predictor also gives a physical response. Prepare the farm under each of two wind conditions, predict both fields and compare velocities at corresponding positions in the declared frame. The model has one set of weights. The two scenes can produce different relationships, different groups of records and different field values.

[The forward pass](#problem) · [Inputs](#inputs) · [Contextual exchange](#exchange) · [Hypergraph](#organization) · [Query reading](#query-reading) · [Physical observations](#cases) · [Training](#learning-work) · [Implementation](#implementation)

<a id="problem"></a>

## 1. The forward pass

Think of a scene as two inventories and a set of conditions. **M** holds individual objects, such as turbines or heat sources. **E** holds regions of the environment. **C** holds prescribed scene-wide conditions. An environment region plays two roles. It contributes its own information and serves as a spatial address for looking up related objects and regions.

1. **Prepare the scene.** Exchange information among the records. The final exchange gives each E address a weighted list of original members. These overlapping lists form a hypergraph.
2. **Read the field.** Locate a query among nearby addresses, combine their lists and read the individual members. A joint decoder predicts all configured channels at the query.
3. **Observe the prediction.** The case adapter restores physical units and applies the same sampling or measurement rule used for the reference.

```mermaid
flowchart TB
    M["M · original objects"] --> ENC["Role encoders<br/>Geometry and C injection"]
    C["C · global conditions"] --> ENC
    E["E · environment regions"] --> ENC
    ENC --> EX["Stacked contextual exchange blocks"]
    EX --> DIR["E-address directory<br/>Original-member hyperedges"]
    EX --> VAL["Individual contextual<br/>member values"]
    DIR --> READ["Query location<br/>Organized member reading"]
    VAL --> READ
    Q["Query q<br/>Coordinates and features"] --> READ
    READ --> OUT["Joint physical field"]
```

*Figure 1. One preparation supplies both the learned organization and the individual values that queries read. The arrows show information flow.*

For fixed weights in inference mode, reuse the preparation across query batches for the same scene. Prepare again after changing the layout, prescribed sources or operating conditions. A change to the model weights also invalidates the preparation.

<a id="notation"></a>

### Notation

The equations describe one scene and omit padding. A matrix row is a receiver and a column is a donor. For example, EM means $E\leftarrow M$. Products, roots and divisions of coordinate vectors act componentwise. Square brackets around a list of vectors denote concatenation.

| Symbol | Meaning |
| --- | --- |
| $\mathcal M,\mathcal E,\mathcal V$ | Present objects, environment regions and their disjoint union |
| $r(i),\mathcal V_r$ | Role of member $i$ and the inventory for role $r\in\{M,E\}$ |
| $i,j,a,q$ | Member, donor, E address and query coordinate |
| $d,d_z,d_y$ | Spatial dimension, contextual width and number of core output channels |
| $N_M,N_E,N_h,L$ | Object count, region count, attention heads and exchange blocks |
| $x_i,f_i,\boldsymbol\ell_i$ | Position, features and positive characteristic lengths of a member |
| $o,\mathbf L,\mathbf c$ | Frame origin, positive per-axis scene scale and global conditions |
| $\omega_i,\mu_i,\nu_{ai}$ | Donor measure, role-normalized inventory measure and access measure |
| $z_C,z_i^{(t)},z_q$ | Encoded conditions, state after block $t$ and encoded query |
| $s_{ij}^h,A_{ij}^h,G_{ij},B_{ij}^h$ | Raw score, donor preference, applied gate and actual message coefficient |
| $\Pi_{ai},D_{ai},\mathcal S_a,\mathcal H_a$ | Full access, retained access, selected set and hyperedge |
| $\eta,\lambda_a(q)$ | Retained mass target and spatial cover weight |
| $t_{ri},\xi_{ari},p_{ari},\rho_{ar}$ | Query score, calibrated score, member preference and role strength |
| $\kappa_{ari},\beta_{ri},v_{ri},m_{ri},h_r$ | Address contribution, combined coefficient, prepared value, local message and role context |
| $\mathbf u_\theta,\widehat{\mathbf y},\mathcal D_{\mathrm{case}},\mathcal O_{\mathrm{case}}$ | Joint core output, physical field, unit conversion and observation operator |

<a id="inputs"></a>

## 2. What belongs in a scene?

The [scene and query contracts](src/honf_forward_core/content_hypergraph/contracts.py) keep identity, geometry and features separate. A member has an original ID, presence mask, position, support lengths, a nonnegative measure and prescribed attributes. IDs keep repeated reads aligned. The features must carry the physical distinctions the predictor needs. For example, two regions with equal centers and widths can still differ in boundary conditions or material composition.

A case adapter chooses the E discretization and summarizes each region. Averaging a material field over a cell discards its internal pattern. An adapter can preserve more detail by supplying additional features. The E discretization also defines how queries locate addresses. Query locations need not coincide with E centers.

The initial state of each present member combines its role-specific encoding with a broadcast condition vector. With $\gamma$ denoting the coordinate features,

$$
\begin{aligned}
\gamma(u)&=[u,\{\sin(2\pi f u),\cos(2\pi f u)\}_{f\in\{1,2,4\}}],\\
z_C&=\operatorname{Enc}_C(\mathbf c),\\
z_i^{(0)}&=\operatorname{Enc}_{r(i)}
\left([f_i,\gamma((x_i-o)/\mathbf L),\boldsymbol\ell_i/\mathbf L]\right)+z_C .
\end{aligned}
$$

If the case omits global conditions, $z_C=0$. A spatially varying source belongs to its owning record. Each block reinjects learned projections of the initial record encodings. In the relation-anchored core, the query encoder receives coordinates and any declared query features, with zero direct operating state. A change of condition reaches the field through the conditioned members and their interactions.

See [initial states and block construction](src/honf_forward_core/content_hypergraph/model_v2.py), [coordinate features](src/honf_forward_core/content_hypergraph/spatial_features_v2.py) and [query encoding](src/honf_forward_core/interaction_reused_member_routing/core.py).

<a id="exchange"></a>

## 3. How members exchange information

Each block updates M from other objects, E from the updated objects, E from regions and finally M from the updated regions. This order lets the environment receive an object's message and send contextual information back within one block. The two directions use separately learned projections and different intermediate states.

```mermaid
flowchart TB
    IN["Block input · M and E"] --> RAW["Reinject original-record encodings"]
    RAW --> MM["1 · M receives M"]
    RAW --> E0["E state carried into exchange"]
    MM --> EM["2 · E receives updated M"]
    E0 --> EM
    EM --> EE["3 · E receives E · E feed-forward"]
    MM --> ME["4 · M receives updated E · M feed-forward"]
    EE --> ME
    ME --> NEXT["Next block or prepared members"]
    EE --> NEXT
```

*Figure 2. M←M excludes the receiving object. E←E includes the receiving region. Each attention and feed-forward update uses layer normalization, a residual connection and the presence mask.*

### Two uses of an interaction score

One score supplies a **relative preference** among donors and a **gate** that can suppress an interaction completely. Keeping these distinct matters. A softmax over a nonempty row always distributes a unit of preference, even when every interaction is weak.

For one head $h$ in one route, let $d_{ij}=x_i-x_j$. Each projected query and key comes from a layer-normalized state and is normalized to unit length. A learned geometric bias augments their similarity.

$$
\begin{aligned}
\zeta_{ij}&=\left[d_{ij}/\mathbf L,\ \|d_{ij}/\mathbf L\|_2,\
\operatorname{asinh}\left(d_{ij}/\sqrt{\boldsymbol\ell_i\odot\boldsymbol\ell_j}\right)\right],\\
s_{ij}^h&=\tau_h\langle\widehat Q_i^h,\widehat K_j^h\rangle+b_h(\zeta_{ij}),
\qquad \tau_h=1+31\operatorname{sigmoid}(\theta_h),\\
A_{ij}^h&=\frac{\omega_j\exp s_{ij}^h}{\sum_{k\in\mathcal A(i)}\omega_k\exp s_{ik}^h}.
\end{aligned}
$$

The eligible set $\mathcal A(i)$ respects role, presence, positive donor measure and the route's self-interaction rule. All donor maxima and sums below use eligible entries. Ineligible entries and empty rows contribute zero.

### How a gate becomes a message

Define $\psi(u)=[u]_+^2/(1+[u]_+^2)$ with $[u]_+=\max(u,0)$. For MM, EM and ME the gate pools headwise differences from each head's strongest donor. Each route learns head weights $\pi=\operatorname{softmax}(\mathbf u)$, a scale $\alpha=0.25+3.75\operatorname{sigmoid}(v)$ and a bias $b$.

$$
G_{ij}=\psi\left(b+\alpha\sum_h\pi_h(s_{ij}^h-\max_k s_{ik}^h)\right).
$$

For EE, let $v_i^h$ be the variance of donor scores in the row, weighted by normalized donor measures. A positive learned width $\tau_E$ sets the scale of the gap before the head results are pooled.

$$
G_{ij}=\sum_h\pi_h\,2\psi\left(1-
\frac{\max_k s_{ik}^h-s_{ij}^h}{\tau_E\sqrt{1+v_i^h}}\right).
$$

Each route shares its gate calibration across blocks. The attention projections differ by block. To send messages, the model multiplies the preference by the gate and normalizes with a guard for weak rows.

$$
Z_i^h=\sum_j A_{ij}^hG_{ij},\qquad
B_{ij}^h=\frac{A_{ij}^hG_{ij}}{Z_i^h+10^{-3}(1-Z_i^h)^2}.
$$

Each head sends $\sum_j B_{ij}^h V_j^h$ to the output projection, where $V_j^h$ is the projected donor value at this stage. The projection bias scales with the mean over heads of $\sum_j B_{ij}^h$. If all gates close, the message vanishes and the residual state survives.

See [ordered attention](src/honf_forward_core/content_hypergraph/staged_attention_v2.py), [gate calibration](src/honf_forward_core/interaction_reused_member_routing/core.py) and [contextual value updates](src/honf_forward_core/continuous_joint/preparation.py).

<a id="organization"></a>

## 4. How exchange produces a hypergraph

In the final block, each environment region has already decided which objects and regions can send it information. HONF reuses the **applied gates** from those two receiving stages to build a directory. No additional grouping network is needed.

```mermaid
flowchart TB
    S["Contextual raw scores · per scene and stage"] --> A["Measure-aware donor softmax A"]
    S --> G["Score calibration · applied gate G"]
    A --> B["Guarded A × G message coefficients"]
    G --> B
    G --> EG["Final E-receiver gates + own-E access"]
    EG --> PI["Access measure · joint row normalization"]
    PI --> D["Full directory Pi → retained directory D"]
```

*Figure 3. The gate $G$ controls access. The head-specific coefficient $B$ carries values during exchange and also supplies the receiver-specific term in the query reader.*

### A weighted list at each address

For a valid address $a$, concatenate its EM and EE gate rows and add unit access to the region itself. This keeps the region's own record available even if its learned self-interaction is weak.

$$
g_{ai}=
\begin{cases}
G^{EM}_{ai} & i\in\mathcal M,\\
G^{EE}_{ai}+\mathbf 1[i=a] & i\in\mathcal E .
\end{cases}
\qquad
\Pi_{ai}=\frac{g_{ai}\nu_{ai}}{\sum_{j\in\mathcal V}g_{aj}\nu_{aj}}.
$$

In `relation_anchored`, $\nu_{ai}=\mu_i$. Each object receives mass $1/N_M$ and each region receives $\omega_i/\sum_{j\in\mathcal E}\omega_j$. Thus the number of objects and the number of environment cells can differ greatly while each nonempty role starts with one unit of mass. In `relation_anchored_active`, each address first renormalizes $\mu_i$ within each role over its positive support. Both variants normalize the final row jointly over M and E. Invalid or empty rows are zero.

### Full and restricted access

The **full** reader uses every positive entry of $\Pi$. The **restricted** reader sorts that row by descending mass across both roles and takes the shortest prefix reaching the target $\eta$. Ties use role then original ID. It adds the region's own positive entry if absent. With $\mathcal S_a$ denoting that selection,

$$
D_{ai}=\Pi_{ai}\mathbf 1[i\in\mathcal S_a],\qquad
\mathcal H_a=\{i\in\mathcal V:D_{ai}>0\}.
$$

**Synthetic example.** Suppose a row has masses $0.60,0.36,0.03,0.01$ with the address's own region last. For $\eta=0.95$, two entries reach $0.96$. Adding the region gives three entries totaling $0.97$. The retained weights keep their original values. The target controls cumulative mass, so a different row may require many more members.

Each $\mathcal H_a$ is a hyperedge. A turbine can appear in many such groups, including groups centered far from it. The adapter sets the number of addresses. The learned relationships determine the membership and weights at each address. Field losses differentiate through the selected weights and through contextual exchange. The sorting and index choices are discrete.

See [member measures](src/honf_forward_core/interaction_reused_member_routing/primitives.py) and [`compile_e_access_directory`](src/honf_forward_core/interaction_reused_member_routing/anchored.py).

<a id="query-reading"></a>

## 5. How one query reads the scene

The adapter supplies nearby addresses with nonnegative weights $\lambda_a(q)$ summing to one. ThermalChannel uses a tensor product of cubic smoothstep weights over at most four centers. WindFarm uses trilinear weights over at most eight. This step depends on geometry. Which members those addresses expose depends on the scene and learned model.

```mermaid
flowchart TB
    Q["Query q"] --> LOC["Neighbor addresses · continuous cover"]
    LOC --> U["Union of accessible original members"]
    U --> S["Score unique query/member pairs once"]
    S --> ROW["Per-address calibration · role preferences"]
    ROW --> COAL["Coalesce coefficients by original member"]
    U --> MSG["Query-relative member messages"]
    COAL --> RED["Weighted M/E reductions"]
    MSG --> RED
    RED --> Y["Joint field decoder"]
    Q --> Y
```

*Figure 4. A query can reach the same member through several addresses. The reader shares the score and local message while preserving the distinct contribution of each address.*

### Which members matter at this location?

Write $P=\Pi$ for full access or $P=D$ for restricted access. For each distinct member reached by a query, a role-specific network scores the normalized query state, normalized member key and geometry. With $\Delta_i=q-x_i$, the geometry comprises $\Delta_i/\mathbf L$, its norm and $\operatorname{asinh}(\Delta_i/\boldsymbol\ell_i)$. Call the score $t_{ri}(q)$.

Within address $a$ and role $r$, use the positive entries of $P$ as weights for a mean $\bar t_{ar}$ and variance $v_{ar}$, dividing by that role's total weight. The query then adjusts the existing access weights.

$$
\begin{aligned}
\xi_{ari}&=4\tanh\left(\frac{t_{ri}-\bar t_{ar}}{4\sqrt{1+v_{ar}}}\right),\\
p_{ari}&=\frac{P_{ai}\exp\xi_{ari}}
{\sum_{j\in\mathcal V_r}P_{aj}\exp\xi_{arj}} .
\end{aligned}
$$

The same score can therefore lead to different preferences in two neighborhoods. A role-specific network also decides how strongly to read this role. The standard reader uses the normalized query state, $\sum_i p_{ari}\xi_{ari}$ and the entropy of $p_{ar}$ divided by the log of the eligible scene-wide role count. Entropy contributes zero for a single eligible member. For the difference $d_{ar}$ between the network's two logits,

$$
\rho_{ar}=\tfrac12\left(1+\frac{d_{ar}}{\sqrt{1+d_{ar}^2}}\right),\qquad
\kappa_{ari}=\lambda_a(q)\rho_{ar}p_{ari},\qquad
\beta_{ri}=\sum_a\kappa_{ari}.
$$

An empty role contributes zero. M and E have independent strengths, so both can be strong at one location. The coefficients $\beta_{ri}$ combine repeated appearances of a member.

**Synthetic example.** Two addresses give the same turbine triples $(\lambda,\rho,p)$ of $(0.6,0.5,0.4)$ and $(0.4,0.75,0.2)$. Its combined coefficient is $0.6\times0.5\times0.4+0.4\times0.75\times0.2=0.18$.

### What does each member contribute?

The local message uses the member's prepared value $v_{ri}$, the query state and offsets at both scene and member scales. The two roles have separate learned maps.

$$
\begin{aligned}
m_{ri}(q)&=\operatorname{SiLU}\left(v_{ri}+W_r^qz_q+b_r^q
+W_r^g\gamma(\Delta_i/\mathbf L)
+W_r^\ell\operatorname{asinh}(\Delta_i/\boldsymbol\ell_i)\right),\\
h_r(q)&=\sum_{i\in\mathcal V_r}\beta_{ri}(q)m_{ri}(q).
\end{aligned}
$$

### What was distinctive about this receiver?

Two regions may both expose the same turbine, yet one received a stronger message from it during exchange. The `receiver_specific` option preserves that difference. For each turbine and head, compare the actual final EM coefficient with its measure-weighted average over valid E receivers.

$$
\bar B_i^h=\frac{\sum_{a\in\mathcal E}\omega_a B_{ai}^{h,EM}}{\sum_{a\in\mathcal E}\omega_a},\qquad
c_i^h(q)=\sum_a\kappa_{aMi}(q)(B_{ai}^{h,EM}-\bar B_i^h).
$$

The reader combines these signed differences with the **donor values captured at that EM stage** and reuses its output projection, applying no additional bias.

$$
\delta h_M(q)=W_o^{EM}\operatorname{concat}_h
\left[\sum_{i\in\mathcal M}c_i^h(q)V_i^{h,EM}\right],\qquad
\mathbf u_\theta(q)=F_\theta([z_q,h_M(q)+\delta h_M(q),h_E(q)]) .
$$

This term introduces no trainable tensors. It vanishes when the donor coefficients are constant across receivers. In `coefficient_only` mode, $\delta h_M=0$. In both modes the [joint head](src/honf_forward_core/interaction_reused_member_routing/core.py) applies layer normalization, two linear layers with SiLU activations and a final linear projection. Every channel can use both roles.

The distinction matters for interpretation. $\Pi$ describes possible access, $\kappa$ describes a query's weighting and the message vectors describe what reaches the head. To estimate the effect of moving a turbine, change the scene and recompute the field. A large access weight alone cannot supply the sign or size of that change.

See [local messages](src/honf_forward_core/interaction_reused_member_routing/detail.py), [packed reading and receiver reuse](src/honf_forward_core/interaction_reused_member_routing/anchored.py) and the [direct edge-by-edge check](tests/test_receiver_specific_message_read.py).

<a id="cases"></a>

## 6. From decoder channels to physical observations

A measurement may require several queries. Let $\mathcal D_{\mathrm{case}}$ restore physical units, including a spatial reference profile when needed. Let $\mathcal O_{\mathrm{case}}$ collect the values a measurement needs, apply its interpolation or derivative stencil and identify valid observations.

$$
\widehat{\mathbf y}(q)=\mathcal D_{\mathrm{case}}(\mathbf u_\theta(q),q),\qquad
\widehat{\mathbf y}_{\mathrm{obs}}=\mathcal O_{\mathrm{case}}[\widehat{\mathbf y}].
$$

### ThermalChannel

The joint decoder predicts four normalized channels for two velocity components, pressure and temperature. The [ThermalChannel adapter](Case_ThermalChannel/src/channelthermal/content_hypergraph.py) recovers physical flow and computes vorticity from a native-grid curl stencil. A shared temperature field supplies fluid, material and surface temperatures. Sampling at the surface and an offset point also gives a normal heat-flux proxy $-k(T_{\mathrm{outside}}-T_{\mathrm{surface}})/\delta$ for conductivity $k$ and offset $\delta$.

The [ThermalChannel response reader](Case_ThermalChannel/src/channelthermal/training/thermal_field_response.py) averages the full and restricted losses. At fixed layout and heat, the Reynolds number and associated kinematic viscosity change together. The reader compares corresponding fluid and member observations. For a joint change of layout and heat at fixed controls and member count, it compares only common fluid observations. Equal counts alone cannot establish correspondence between two members' surfaces.

### WindFarm

The [WindFarm adapter](Case_WindFarm/src/windfarm/content_hypergraph.py) converts three normalized residual channels to velocities in metres per second and adds a height-dependent profile fitted on TRAIN. The [WindFarm response reader](Case_WindFarm/src/windfarm/training/field_response.py) uses the full view and physical scales for the three volume velocity components. Positions come from both native center grids within their common bounds. Each endpoint interpolates at the same supplied positions in its saved downstream, crosswind and vertical frame.

This supports direction-category changes for one layout and whole-layout changes at a common direction. The former compares wind-relative coordinates. The latter can involve multiple turbines or a different turbine count. Neither comparison isolates the effect of moving a single turbine. Likewise, a joint layout-and-heat change in ThermalChannel does not identify an effect of geometry alone.

<a id="learning-work"></a>

## 7. Training one predictor for fields and responses

A good reconstruction can still miss a small change between operating points. Conversely, a predictor with the same additive bias in both scenes can predict their difference exactly. The staged recipe therefore keeps absolute reconstruction active throughout training and adds measured field differences once the model has learned an initial field.

| Stage in the standard 2,000-epoch recipe | Evidence used at a native optimizer update |
| --- | --- |
| Epochs 1–500 | Native TRAIN scenes and the case's absolute reconstruction objective |
| Epochs 501–2,000 | The same reconstruction objective plus supported operating and structural comparisons |

Use [`field_response_schedule()`](src/honf_runtime/protected_response.py) to generate the default 500 + 1,500 schedule for a fresh native recipe. The [example policy](configs/examples/protected_factual_response.json) sets `factual_response.reconstruction_epochs`. The training horizon sets the endpoint. The prefix, quotas, ramp and gradient budget are configurable. Extending an existing training horizon continues the current stage and sampler state.

### Which changes can the data support?

The reader declares which conditions must change and which observations are comparable. The shared pair builder groups TRAIN records by the remaining conditions and requires every declared change to occur. A case with a more specialized comparison rule can supply explicit measured pairs. The training plan records pair counts, covered scenes, groups, physical field definitions and the draw budget. An empty pool contributes no signal.

Operating and structural pools have separate samplers. With both available, each native update draws one operating pair. Across every 15 active updates, four also draw a second operating pair and five others draw a structural pair. This gives **19 operating and 5 structural draws per 15 updates**, with at most two pairs on one update. The cycle continues across epoch boundaries.

### What is the response loss?

A *factual pair* consists of two observed TRAIN scenes. For pair $p$, field $f$ and common physical observation $k$, subtract the first endpoint from the second. Use this same sign for the predicted change $\Delta\widehat y_{pfk}^{(v)}$ in each requested read view $v$ and for the reference change $\Delta y_{pfk}$. The two endpoints share model parameters and each has its own preparation.

Let $\mathcal I_b$ contain the supported pair-field draws in branch $b$. Write $\mathcal W$ for the requested views, $m_{pfk}$ for the supplied physical mass, $\alpha_f$ for the field weight and $\sigma_f$ for its positive TRAIN scale. The [signed-change calculation](src/honf_runtime/factual_response.py) and [branch aggregation](src/honf_runtime/protected_response.py) give

$$
\begin{aligned}
E_{pf}&=\frac{1}{|\mathcal W|}
\sum_{v\in\mathcal W}\sum_{k\ {\mathrm{valid}}}m_{pfk}
\left(\frac{\Delta\widehat y_{pfk}^{(v)}-\Delta y_{pfk}}{\sigma_f}\right)^2,\\
\mathcal L_b&=\frac{\sum_{(p,f)\in\mathcal I_b}\alpha_f E_{pf}}
{\sum_{(p,f)\in\mathcal I_b}\alpha_f}.
\end{aligned}
$$

The reader supplies the physical quadrature or sampling weights. Only positive common mass enters the sum. The branch denominator counts supported field weights across all draws, so a second operating draw does not double the branch weight. A measured zero change is useful evidence against a spurious response. A missing observation supplies no target.

The trainer accepts native scales or computes weighted population standard deviations from valid TRAIN observations. A constant field needs an explicit positive scale. Dividing by a field scale keeps the comparison well defined even when the measured change is zero. The resolution floor counts detectable changes for diagnostics without discarding invariant targets.

### How much can the response change an update?

Let $g_0$ be the native gradient and $g_b=\nabla_\theta\mathcal L_b$ for each available branch. The default budget grows over the first 40 joint epochs. At epoch $e$ after a prefix of $e_0$ epochs, the limit is

$$
R=0.2\,\min\left(1,\frac{e-e_0}{40}\right)\|g_0\|_2,\qquad e>e_0.
$$

1. Track a moving average $n_b$ of each branch norm with decay $0.95$. For a nonzero branch, start with coefficient $a_b=R[1+\min(0,\cos(g_0,g_b))]/\max(\|g_b\|_2,n_b)$. A zero gradient contributes zero.
2. When both branches contribute, cap the scaled structural norm at the scaled operating norm. Reduce it further by the factor $1+\min(0,\cos(g_{\mathrm{operating}},g_{\mathrm{structural}}))$.
3. Sum the scaled branch gradients and limit the norm of this **combined** vector to $R$. Add it to $g_0$, apply the configured global gradient clipping and take one AdamW step.

This bounds the gradient entering the optimizer. Momentum and adaptive scaling still affect the actual parameter displacement. The trainer records branch norms, alignments and projections on that displacement. For a small step $\Delta\theta$, a positive $g_b^\top\Delta\theta$ indicates a first-order increase in the sampled branch loss. Held-out physical errors remain necessary to judge predictive quality.

<a id="implementation"></a>

## 8. Following the code

### Prepare and decode

For a new model, the case supplies `base_core_config`, a `SceneBatch` and a `QueryBatch` with address indices and cover weights. This example selects receiver-specific reuse explicitly. The low-level factory defaults to `coefficient_only`. For an existing model, reconstruct the saved configuration and load its weights and adapter transforms before prediction.

```python
from honf_forward_core.models import build_model, relation_anchored_config

config = relation_anchored_config(
    "relation_anchored",
    base_core_config,
    message_reuse="receiver_specific",
    retained_mass=0.95,
)
core = build_model("relation_anchored", config).eval()
prepared = core.prepare(scene)
full = core.decode(prepared, queries)
normalized_channels = full.joint_fields

# To compare both access modes in one pass over the same scene
full, restricted, shared_work = core.decode_paired(prepared, queries)
```

Bare `decode` uses full access unless a read override is active. To request restricted access alone, pass `intervention={"read_mode": "restricted"}`. The `decode_paired` call compares **two views of one scene**. A physical response compares **two scenes** using the same view or the same set of views at each endpoint.

| Follow this operation | Source and call |
| --- | --- |
| Construct a fresh core | [Model factory](src/honf_forward_core/models.py) → `relation_anchored_config` → `build_model` |
| Prepare members and directory | [Anchored core](src/honf_forward_core/interaction_reused_member_routing/anchored.py) → `prepare` → `_finalize_native_preparation` → `compile_e_access_directory` |
| Read one tile of queries | [Anchored core](src/honf_forward_core/interaction_reused_member_routing/anchored.py) → `_decode_tile` → `_packed_memberships`, `_raw_union_scores` and `_read_packed` |
| Inspect the joint head | `decode_head_inputs` and `evaluate_head_inputs` expose the receiver contribution and the other head inputs |
| Build a training task | [Training entry](tools/relation_anchored_train.py) → `build` → case factory → [`attach_factual_response`](src/honf_runtime/factual_response.py) |
| Apply the staged policy | [`attach_protected_response`](src/honf_runtime/protected_response.py) registers hooks around the optimizer step in [`TrainingEngine.fit`](src/honf_runtime/unified_training.py) |

### Where the computation goes

The contextual scores include dense region-to-region comparisons, with quadratic cost in the number of regions. The query reader, by contrast, works on the union of accessible members from the covered rows. A sparse directory can reduce query cost while leaving scene preparation expensive. The number of active query–member pairs can also change as training progresses.

Shared indexing lets several address reads or two access modes reuse the same query–member work. Each mode still computes its own probabilities. On eligible FP32 CUDA training paths, [fused kernels](src/honf_forward_core/interaction_reused_member_routing/training_kernels.py) combine indexed gathers with arithmetic to reduce temporary tensors and memory traffic. [Execution settings](src/honf_runtime/field_execution.py) control indexing separately for the native and joint stages. Decoder tiles can retain activations for backward or recompute them to save memory. A live-allocation threshold can switch subsequent tiles to recomputation. Set it in bytes or as a fraction of available device memory at launch. It cannot guarantee a peak memory bound for the entire update.

Compare complete epochs at comparable model ages, including response work, with identical sampling and optimizer settings. Check peak allocated and reserved memory, loss components and actual updates. For a new dataset, start with [the integration and testing guide](SUPPORT.md). The [project overview](README.md) shows example fields, responses and learned organizations. The four [diagram sources](docs/assets/model_explain/README.md) follow the order of this article.
