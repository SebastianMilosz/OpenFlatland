#include "drawable_spiking_neural_network.hpp"

#include "colorize_number.hpp"
#include "font_factory.hpp"

#include <MathUtilities.h>

#include <algorithm>
#include <cmath>
#include <limits>

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
DrawableSpikingNeuralNetwork::DrawableSpikingNeuralNetwork(const std::string& name, ObjectNode* parent) :
    SpikingNeuralNetwork(name, parent)
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
DrawableSpikingNeuralNetwork::~DrawableSpikingNeuralNetwork()
{

}

/*****************************************************************************/
/**
  * @brief Inputs of the step are kept for the input bar and the node info
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::Prepare(const thrust::host_vector<float>& dataInput, const uint32_t outputCount,
                                           const std::vector<SnnPortDesc>& ports)
{
    m_dataInput = dataInput;
    SpikingNeuralNetwork::Prepare(dataInput, outputCount, ports);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::Finish(thrust::host_vector<float>& dataOutput)
{
    SpikingNeuralNetwork::Finish(dataOutput);
    m_dataOutput = dataOutput;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t DrawableSpikingNeuralNetwork::GetNodeCount() const
{
    return m_CurrentSize.X() * m_CurrentSize.Y();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool DrawableSpikingNeuralNetwork::IsValidNode(int32_t nodeId) const
{
    return (nodeId >= 0) && (static_cast<uint32_t>(nodeId) < GetNodeCount());
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::Select(int32_t nodeId)
{
    m_selected = IsValidNode(nodeId) ? nodeId : NO_NODE;
}

/*****************************************************************************/
/**
  * @brief Leaving the canvas (NO_NODE) also ends the slot focus
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::OnHover(int32_t nodeId)
{
    m_hovered = IsValidNode(nodeId) ? nodeId : NO_NODE;

    if (m_hovered == NO_NODE)
    {
        m_focus = Focus();
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
int32_t DrawableSpikingNeuralNetwork::GetHovered() const
{
    return IsValidNode(m_hovered) ? m_hovered : NO_NODE;
}

/*****************************************************************************/
/**
  * @brief Position of the node in model space.
  *        Currently derived from the grid layout, neighbour distance is 1.0.
  *        Replace this when nodes get their own (mesh) positions.
 **
******************************************************************************/
sf::Vector2f DrawableSpikingNeuralNetwork::NodePosition(uint32_t nodeId) const
{
    const codeframe::Point2D<unsigned int> coord = OffsetToCoordinate(nodeId);
    return {static_cast<float>(coord.X()), static_cast<float>(coord.Y())};
}

/*****************************************************************************/
/**
  * @brief Euclidean distance between two nodes in model space
 **
******************************************************************************/
float DrawableSpikingNeuralNetwork::NodeDistance(uint32_t nodeA, uint32_t nodeB) const
{
    const sf::Vector2f d = NodePosition(nodeA) - NodePosition(nodeB);
    return std::sqrt(d.x * d.x + d.y * d.y);
}

/*****************************************************************************/
/**
  * @brief Fits the bounding box of all nodes into the drawing area between
  *        input and output slots, keeping the aspect ratio.
 **
******************************************************************************/
DrawableSpikingNeuralNetwork::ViewTransform DrawableSpikingNeuralNetwork::GetView(float width, float height) const
{
    ViewTransform view;
    const uint32_t nodeCount = GetNodeCount();

    if (nodeCount == 0U)
    {
        return view;
    }

    sf::Vector2f minPos = NodePosition(0U);
    sf::Vector2f maxPos = minPos;

    for (uint32_t n = 1U; n < nodeCount; n++)
    {
        const sf::Vector2f p = NodePosition(n);
        minPos.x = std::min(minPos.x, p.x);
        minPos.y = std::min(minPos.y, p.y);
        maxPos.x = std::max(maxPos.x, p.x);
        maxPos.y = std::max(maxPos.y, p.y);
    }

    const float areaTop    = LABEL_HEIGHT + SLOT_HEIGHT + VIEW_MARGIN;
    const float areaWidth  = width  - 2.0f * VIEW_MARGIN;
    const float areaHeight = height - 2.0f * (LABEL_HEIGHT + SLOT_HEIGHT + VIEW_MARGIN);

    if (areaWidth <= 0.0f || areaHeight <= 0.0f)
    {
        return view;
    }

    // One neighbour distance (1.0) more than the node extent, the heat map
    // cells around the outer nodes fill the area exactly
    const float extentX = maxPos.x - minPos.x + 1.0f;
    const float extentY = maxPos.y - minPos.y + 1.0f;

    // Uniform scale so on-screen distances stay proportional to model distances
    const float scale = std::min(areaWidth / extentX, areaHeight / extentY);

    // Center the node cloud inside the area
    view.scale        = scale;
    view.modelMin     = minPos;
    view.screenOrigin = {VIEW_MARGIN + (areaWidth  - extentX * scale) * 0.5f + scale * 0.5f,
                         areaTop     + (areaHeight - extentY * scale) * 0.5f + scale * 0.5f};
    view.valid        = true;

    return view;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
sf::Vector2f DrawableSpikingNeuralNetwork::ToScreen(const ViewTransform& view, const sf::Vector2f& modelPos) const
{
    return view.screenOrigin + (modelPos - view.modelMin) * view.scale;
}

/*****************************************************************************/
/**
  * @brief Nearest node within PICK_RADIUS pixels, or NO_NODE.
  *        Linear search, good enough for now, use a spatial index for big meshes.
 **
******************************************************************************/
int32_t DrawableSpikingNeuralNetwork::PickNode(const ViewTransform& view, const sf::Vector2f& screenPos) const
{
    // Inside the cell of a node, at least PICK_RADIUS for small cells
    const float radius = std::max(CellSize(view) * 0.71f, PICK_RADIUS);

    int32_t bestNode = NO_NODE;
    float   bestDist2 = radius * radius;

    const uint32_t nodeCount = GetNodeCount();
    for (uint32_t n = 0U; n < nodeCount; n++)
    {
        const sf::Vector2f d = ToScreen(view, NodePosition(n)) - screenPos;
        const float dist2 = d.x * d.x + d.y * d.y;

        if (dist2 <= bestDist2)
        {
            bestDist2 = dist2;
            bestNode  = static_cast<int32_t>(n);
        }
    }

    return bestNode;
}

/*****************************************************************************/
/**
  * @brief Converts mouse pixel coordinates (relative to the drawn texture)
  *        to the nearest node and updates hover state
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::OnHoverPixels(float pixelX, float pixelY, float width, float height)
{
    // Input and output bars first, a slot or a group shows its reach
    m_focus = PickSlot(pixelX, pixelY, width, height);

    if (m_focus.side != FocusSide::NONE)
    {
        m_hovered = NO_NODE;
        return;
    }

    const ViewTransform view = GetView(width, height);

    if (view.valid == false)
    {
        OnHover(NO_NODE);
        return;
    }

    m_hovered = PickNode(view, {pixelX, pixelY});
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    // If no data is available, skip rendering
    if (m_dataInput.size() == 0U)
    {
        return;
    }

    const float width  = static_cast<float>(target.getSize().x);
    const float height = static_cast<float>(target.getSize().y);

    const SegmentLayouts inputLayouts  = LayoutSegments(m_inputSegments , m_dataInput.size() , width);
    const SegmentLayouts outputLayouts = LayoutSegments(m_outputSegments, m_dataOutput.size(), width);

    // Inputs on top: group names, then values. Outputs at the bottom: values, then names
    DrawBar(target, states, inputLayouts , m_dataInput , LABEL_HEIGHT, 0.0f, false);
    DrawBar(target, states, outputLayouts, m_dataOutput, height - LABEL_HEIGHT - SLOT_HEIGHT, height - LABEL_HEIGHT, true);

    const ViewTransform view = GetView(width, height);

    if (view.valid == false)
    {
        return;
    }

    const uint32_t     nodeCount = GetNodeCount();
    const float        cellSize  = CellSize(view);
    const sf::Vector2f halfBox(cellSize * 0.5f, cellSize * 0.5f);

    // Heat map: the reach of a hovered input or output slot, otherwise the chosen map.
    // The opposite bar marks the slots the hovered one is connected with
    const std::vector<Link> links = CollectLinks();
    std::vector<sf::Color>  colors;

    if (m_focus.side == FocusSide::NONE)
    {
        colors = HeatColors(links);
    }
    else
    {
        std::vector<float> oppositeReach;
        std::vector<float> reach;

        if (m_focus.side == FocusSide::INPUT)
        {
            reach = ForwardReach(links, m_focus, oppositeReach);
            DrawReachMarks(target, states, outputLayouts, oppositeReach, height - LABEL_HEIGHT - SLOT_HEIGHT);
        }
        else
        {
            reach = BackwardReach(links, m_focus.start, m_focus.count, oppositeReach);
            DrawReachMarks(target, states, inputLayouts, oppositeReach, LABEL_HEIGHT);
        }

        const float maxReach = reach.empty() ? 0.0f : *std::max_element(reach.begin(), reach.end());

        for (const float value : reach)
        {
            colors.push_back(HeatColor(ReachShade(value, maxReach)));
        }
    }

    DrawHeatMap(target, states, view, colors);
    DrawConnections(target, states, view, inputLayouts);

    // Output neurons are the last ones of the pool, connected to their output slot
    sf::RectangleShape overlay;
    overlay.setSize({cellSize, cellSize});
    overlay.setFillColor(sf::Color::Transparent);

    sf::Text label(FontFactory::GetFont(), "", 10U);
    sf::VertexArray outputLines(sf::PrimitiveType::Lines);

    const bool outputColors = (m_focus.side == FocusSide::NONE) && (m_heatMap == MAP_OUTPUT_REACH);

    for (const SegmentLayout& layout : outputLayouts)
    {
        const float slotWidth = (layout.segment.count > 0U) ? (layout.width / layout.segment.count) : 0.0f;

        for (uint32_t pos = 0U; pos < layout.segment.count; pos++)
        {
            const uint32_t outIndex = layout.segment.start + pos;

            if (outIndex >= nodeCount)
            {
                continue;
            }

            // Output reach map: every output has its own colour, shown on its slot too
            const sf::Color color = outputColors ? OutputColor(outIndex) : SegmentColor(layout.segment.name);

            if (outputColors)
            {
                sf::VertexArray mark(sf::PrimitiveType::Triangles);
                appendQuad(mark, {layout.x + pos * slotWidth, height - LABEL_HEIGHT - SLOT_HEIGHT}, {slotWidth, 3.0f}, color);
                target.draw(mark, states);
            }

            const uint32_t     node   = nodeCount - 1U - outIndex;
            const sf::Vector2f center = ToScreen(view, NodePosition(node));
            const sf::Vector2f slot(SlotX(outputLayouts, outIndex), height - LABEL_HEIGHT - SLOT_HEIGHT);

            outputLines.append({center, sf::Color(color.r, color.g, color.b, 150U)});
            outputLines.append({slot  , sf::Color(color.r, color.g, color.b, 150U)});

            overlay.setPosition(center - halfBox);
            overlay.setOutlineColor(color);
            overlay.setOutlineThickness(2.0f);
            target.draw(overlay, states);

            label.setString(SlotLabel(layout.segment, pos));
            label.setFillColor(color);
            label.setPosition(center + sf::Vector2f(cellSize * 0.5f + 2.0f, -cellSize * 0.5f - 6.0f));
            target.draw(label, states);
        }
    }

    target.draw(outputLines, states);

    // --- Interaction overlays on top of everything else ---
    if (IsValidNode(m_selected))
    {
        overlay.setPosition(ToScreen(view, NodePosition(m_selected)) - halfBox);
        overlay.setOutlineColor(sf::Color::Red);
        overlay.setOutlineThickness(2.0f);
        target.draw(overlay, states);
    }

    if (IsValidNode(m_hovered))
    {
        overlay.setPosition(ToScreen(view, NodePosition(m_hovered)) - halfBox);
        overlay.setOutlineColor(sf::Color::Yellow);
        overlay.setOutlineThickness(1.5f);
        target.draw(overlay, states);
    }
}

/*****************************************************************************/
/**
  * @brief One bar of values (inputs or outputs) with coloured group names
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::DrawBar(sf::RenderTarget& target, sf::RenderStates states, const SegmentLayouts& layouts,
                                           const thrust::host_vector<float>& values, const float barTop, const float labelTop, const bool slotLabels) const
{
    sf::VertexArray quads(sf::PrimitiveType::Triangles);
    sf::VertexArray separators(sf::PrimitiveType::Lines);
    sf::Text        label(FontFactory::GetFont(), "", 10U);

    for (const SegmentLayout& layout : layouts)
    {
        const sf::Color color     = SegmentColor(layout.segment.name);
        const float     slotWidth = (layout.segment.count > 0U) ? (layout.width / layout.segment.count) : 0.0f;

        // Group row, dim group colour with its name when it fits
        appendQuad(quads, {layout.x, labelTop}, {layout.width, LABEL_HEIGHT}, sf::Color(color.r / 3U, color.g / 3U, color.b / 3U));

        label.setString(layout.segment.name);
        label.setFillColor(color);
        if (label.getLocalBounds().size.x + 4.0f > layout.width)
        {
            label.setString(layout.segment.name.substr(0U, 1U));
        }
        label.setPosition({layout.x + 2.0f, labelTop - 1.0f});
        target.draw(label, states);

        // Values
        for (uint32_t pos = 0U; pos < layout.segment.count; pos++)
        {
            const uint32_t index = layout.segment.start + pos;
            const float    value = (index < values.size()) ? values[index] : 0.0f;

            appendQuad(quads, {layout.x + pos * slotWidth, barTop}, {slotWidth, SLOT_HEIGHT}, HeatColor(value));
        }

        separators.append({{layout.x, std::min(barTop, labelTop)}, color});
        separators.append({{layout.x, std::max(barTop, labelTop) + LABEL_HEIGHT}, color});
    }

    target.draw(quads, states);
    target.draw(separators, states);

    // Names of single slots (motor outputs) drawn over the values
    if (slotLabels)
    {
        for (const SegmentLayout& layout : layouts)
        {
            const float slotWidth = (layout.segment.count > 0U) ? (layout.width / layout.segment.count) : 0.0f;

            for (uint32_t pos = 0U; pos < layout.segment.count; pos++)
            {
                label.setString(SlotLabel(layout.segment, pos));
                label.setFillColor(sf::Color::White);
                label.setPosition({layout.x + pos * slotWidth + 2.0f, barTop - 2.0f});
                target.draw(label, states);
            }
        }
    }
}

/*****************************************************************************/
/**
  * @brief Synapses drawn as the selected view
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::DrawConnections(sf::RenderTarget& target, sf::RenderStates states, const ViewTransform& view,
                                                   const SegmentLayouts& inputLayouts) const
{
    const uint32_t synapseSize = GetSynapseSize();
    const uint32_t nodeCount   = GetNodeCount();
    const int32_t  focus       = IsValidNode(m_hovered) ? m_hovered : m_selected;

    if ((m_connectionView == VIEW_HOVERED) && (IsValidNode(focus) == false))
    {
        return;
    }

    const sf::Color excitatoryColor(255, 140, 40);
    const sf::Color inhibitoryColor(60, 120, 255);

    sf::VertexArray lines(sf::PrimitiveType::Lines);

    for (uint32_t node = 0U; node < nodeCount; node++)
    {
        const sf::Vector2f target_center = ToScreen(view, NodePosition(node));

        for (uint32_t n = 0U; n < synapseSize; n++)
        {
            const uint32_t idx = node * synapseSize + n;

            if ((idx >= m_Synapse.Link.size()) || (idx >= m_Synapse.Weight.size()))
            {
                break;
            }

            const float link    = m_Synapse.Link[idx];
            const float weight  = m_Synapse.Weight[idx];
            const float learned = (idx < m_Synapse.Stability.size()) ? m_Synapse.Stability[idx] : 0.0f;
            const float innate  = (idx < m_Synapse.Innate.size())    ? m_Synapse.Innate[idx]    : 0.0f;
            const float stable  = std::max(learned, innate);   // the stronger bond protects

            if (link == 0.0f)
            {
                break;
            }
            if (weight <= 0.0f)
            {
                continue;
            }

            sf::Vector2f sourcePoint;
            sf::Color    color;
            int32_t      source = NO_NODE;

            if (link > 0.0f)
            {
                source = static_cast<int32_t>(link);
                if (IsValidNode(source) == false)
                {
                    continue;
                }
                sourcePoint = ToScreen(view, NodePosition(source));
                color       = IsInhibitory(source, m_CurrentSize.X()) ? inhibitoryColor : excitatoryColor;
            }
            else
            {
                // Senses have no place on the grid: the line runs to the input slot above the brain,
                // in the colour of its sense
                const uint32_t inPos = static_cast<uint32_t>(std::fabs(link));
                sourcePoint = { SlotX(inputLayouts, inPos), LABEL_HEIGHT + SLOT_HEIGHT };
                color       = SenseColor(inPos);
            }

            switch (m_connectionView)
            {
                case VIEW_DENSITY:
                {
                    // Faint lines add up, many strong overlapping synapses glow
                    color.a = static_cast<uint8_t>(std::min(255.0f, weight * DENSITY_ALPHA * (1.0f + stable)));
                    break;
                }
                case VIEW_ALL_LINES:
                {
                    color = ColorizeNumber_IronBown<float>(weight);
                    break;
                }
                case VIEW_HOVERED:
                {
                    const bool incoming = ((int32_t)node == focus);
                    const bool outgoing = (source == focus);

                    if ((incoming == false) && (outgoing == false))
                    {
                        continue;
                    }
                    // Incoming keeps its source colour (sense, excitatory or inhibitory neuron),
                    // outgoing is white: short wiring and long sense lines are told apart
                    color   = incoming ? color : sf::Color(235, 235, 235);
                    color.a = static_cast<uint8_t>(80.0f + 175.0f * std::min(weight, 1.0f));
                    break;
                }
                case VIEW_STRONG:
                {
                    if ((weight < STRONG_WEIGHT) && (stable < STRONG_STABILITY))
                    {
                        continue;
                    }
                    color.a = 200U;
                    break;
                }
                default:
                {
                    break;
                }
            }

            lines.append({sourcePoint  , color});
            lines.append({target_center, color});
        }
    }

    if (m_connectionView == VIEW_DENSITY)
    {
        states.blendMode = sf::BlendAdd;
    }

    target.draw(lines, states);
}

/*****************************************************************************/
/**
  * @brief Small groups get a minimum width, the rest share the bar by size
 **
******************************************************************************/
DrawableSpikingNeuralNetwork::SegmentLayouts DrawableSpikingNeuralNetwork::LayoutSegments(const Segments& segments, const uint32_t total, const float width) const
{
    Segments used = segments;

    // Without layer information everything is one group
    if (used.empty() && (total > 0U))
    {
        used.push_back({ "Data", 0U, total });
    }

    uint32_t usedTotal = 0U;
    for (const Segment& segment : used)
    {
        usedTotal += segment.count;
    }

    SegmentLayouts layouts;

    if (usedTotal == 0U)
    {
        return layouts;
    }

    const float proportional = width / usedTotal;

    float    fixedWidth = 0.0f;
    uint32_t flexCount  = 0U;

    for (const Segment& segment : used)
    {
        if (segment.count * proportional < MIN_SEGMENT_WIDTH)
        {
            fixedWidth += MIN_SEGMENT_WIDTH;
        }
        else
        {
            flexCount += segment.count;
        }
    }

    const float unit = (flexCount > 0U) ? std::max((width - fixedWidth) / flexCount, 0.0f) : 0.0f;

    float x = 0.0f;
    for (const Segment& segment : used)
    {
        SegmentLayout layout;
        layout.segment = segment;
        layout.x       = x;
        layout.width   = (segment.count * proportional < MIN_SEGMENT_WIDTH) ? MIN_SEGMENT_WIDTH : (segment.count * unit);
        layouts.push_back(layout);
        x += layout.width;
    }

    return layouts;
}

/*****************************************************************************/
/**
  * @brief Center x of a slot in a bar
 **
******************************************************************************/
float DrawableSpikingNeuralNetwork::SlotX(const SegmentLayouts& layouts, const uint32_t index) const
{
    for (const SegmentLayout& layout : layouts)
    {
        if ((index >= layout.segment.start) && (index < layout.segment.start + layout.segment.count))
        {
            const float slotWidth = layout.width / layout.segment.count;
            return layout.x + (index - layout.segment.start + 0.5f) * slotWidth;
        }
    }
    return 0.0f;
}

/*****************************************************************************/
/**
  * @brief Spikes in the 64 step history, 0..1
 **
******************************************************************************/
float DrawableSpikingNeuralNetwork::FiringRate(const uint32_t node) const
{
    return (node < m_Output.size()) ? (__builtin_popcountll(m_Output[node]) / 64.0f) : 0.0f;
}

/*****************************************************************************/
/**
  * @brief Input index as group name and position, e.g. Scent[1]
 **
******************************************************************************/
std::string DrawableSpikingNeuralNetwork::InputLabel(const uint32_t index) const
{
    for (const Segment& segment : m_inputSegments)
    {
        if ((index >= segment.start) && (index < segment.start + segment.count))
        {
            return segment.name + "[" + utilities::math::IntToStr(index - segment.start) + "]";
        }
    }
    return "in[" + utilities::math::IntToStr(index) + "]";
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
std::string DrawableSpikingNeuralNetwork::SlotLabel(const Segment& segment, const uint32_t pos)
{
    // Motor neurons: turn left, turn right, forward
    if ((segment.name == "Motor") && (segment.count == 3U))
    {
        static const char* MOTOR_LABELS[3] = { "L", "R", "F" };
        return MOTOR_LABELS[pos];
    }
    return utilities::math::IntToStr(pos);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::SetConnectionView(const int view)
{
    m_connectionView = std::clamp(view, 0, VIEW_CNT - 1);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::SetHeatMap(const int map)
{
    m_heatMap = std::clamp(map, 0, MAP_CNT - 1);
}

/*****************************************************************************/
/**
  * @brief Synapse steps followed for the input and output reach
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::SetReachSteps(const int steps)
{
    m_reachSteps = static_cast<uint32_t>(std::clamp(steps, 1, static_cast<int>(REACH_STEPS_MAX)));
}

/*****************************************************************************/
/**
  * @brief Name and value of the hovered slot or group, empty without focus
 **
******************************************************************************/
std::string DrawableSpikingNeuralNetwork::GetFocusLabel() const
{
    return m_focus.label;
}

/*****************************************************************************/
/**
  * @brief Distinct colours for the outputs in the output reach map, the
  *        three motors are red (L), green (R) and blue (F)
 **
******************************************************************************/
sf::Color DrawableSpikingNeuralNetwork::OutputColor(const uint32_t index)
{
    static const sf::Color PALETTE[] =
    {
        sf::Color(255,  70,  70), sf::Color( 70, 230,  90), sf::Color( 80, 140, 255),
        sf::Color(255, 220,  60), sf::Color(230,  80, 230), sf::Color( 60, 220, 220)
    };

    return PALETTE[index % (sizeof(PALETTE) / sizeof(PALETTE[0]))];
}

/*****************************************************************************/
/**
  * @brief Side of the square drawn for one node: one neighbour distance
 **
******************************************************************************/
float DrawableSpikingNeuralNetwork::CellSize(const ViewTransform& view) const
{
    return std::max(view.scale, 2.0f);
}

/*****************************************************************************/
/**
  * @brief All used synapses with a positive weight, decoded once per frame
 **
******************************************************************************/
std::vector<DrawableSpikingNeuralNetwork::Link> DrawableSpikingNeuralNetwork::CollectLinks() const
{
    std::vector<Link> links;

    const uint32_t synapseSize = GetSynapseSize();
    const uint32_t nodeCount   = GetNodeCount();

    links.reserve(static_cast<std::size_t>(nodeCount) * synapseSize);

    for (uint32_t node = 0U; node < nodeCount; node++)
    {
        for (uint32_t n = 0U; n < synapseSize; n++)
        {
            const uint32_t idx = node * synapseSize + n;

            if ((idx >= m_Synapse.Link.size()) || (idx >= m_Synapse.Weight.size()))
            {
                break;
            }

            const float link    = m_Synapse.Link[idx];
            const float weight  = m_Synapse.Weight[idx];

            if (link == 0.0f)
            {
                break; // rows are packed, the rest is empty
            }
            if (weight <= 0.0f)
            {
                continue;
            }

            if (link > 0.0f)
            {
                const uint32_t source = static_cast<uint32_t>(link);

                if (source < nodeCount)
                {
                    links.push_back({node, source, false, weight});
                }
            }
            else
            {
                links.push_back({node, static_cast<uint32_t>(std::fabs(link)), true, weight});
            }
        }
    }

    return links;
}

/*****************************************************************************/
/**
  * @brief Colour of every node for the chosen map
 **
******************************************************************************/
std::vector<sf::Color> DrawableSpikingNeuralNetwork::HeatColors(const std::vector<Link>& links) const
{
    const uint32_t     nodeCount = GetNodeCount();
    std::vector<float> values(nodeCount, 0.0f);
    std::vector<sf::Color> colors(nodeCount, sf::Color::Black);

    switch (m_heatMap)
    {
        case MAP_POTENTIAL:
        {
            for (uint32_t node = 0U; node < nodeCount; node++)
            {
                const float level     = (node < m_IntegrateLevel.size())     ? m_IntegrateLevel[node]     : 0.0f;
                const float threshold = (node < m_IntegrateThreshold.size()) ? m_IntegrateThreshold[node] : 0.0f;

                colors[node] = HeatColor((threshold > 0.0f) ? (level / threshold) : 0.0f);
            }
            return colors;
        }
        case MAP_THRESHOLD:
        {
            float minValue = std::numeric_limits<float>::max();
            float maxValue = std::numeric_limits<float>::lowest();

            for (uint32_t node = 0U; (node < nodeCount) && (node < m_IntegrateThreshold.size()); node++)
            {
                minValue = std::min(minValue, m_IntegrateThreshold[node]);
                maxValue = std::max(maxValue, m_IntegrateThreshold[node]);
            }

            const float range = maxValue - minValue;

            for (uint32_t node = 0U; (node < nodeCount) && (node < m_IntegrateThreshold.size()); node++)
            {
                colors[node] = HeatColor((range > 0.0f) ? ((m_IntegrateThreshold[node] - minValue) / range) : 0.0f);
            }
            return colors;
        }
        case MAP_WIRING:
        {
            for (const Link& link : links)
            {
                values[link.target] += link.weight;
            }

            const float maxValue = values.empty() ? 0.0f : *std::max_element(values.begin(), values.end());

            for (uint32_t node = 0U; node < nodeCount; node++)
            {
                colors[node] = HeatColor((maxValue > 0.0f) ? (values[node] / maxValue) : 0.0f);
            }
            return colors;
        }
        case MAP_INPUT_REACH:
        {
            // Weighted mix of the sense colours, brightness by the total input weight
            std::vector<sf::Color> inputColor(m_dataInput.size(), SegmentColor(""));
            for (const Segment& segment : m_inputSegments)
            {
                for (uint32_t pos = 0U; (pos < segment.count) && (segment.start + pos < inputColor.size()); pos++)
                {
                    inputColor[segment.start + pos] = SegmentColor(segment.name);
                }
            }

            std::vector<float> red(nodeCount, 0.0f);
            std::vector<float> green(nodeCount, 0.0f);
            std::vector<float> blue(nodeCount, 0.0f);

            for (const Link& link : links)
            {
                if (link.fromInput && (link.source < inputColor.size()))
                {
                    values[link.target] += link.weight;
                    red[link.target]    += link.weight * inputColor[link.source].r;
                    green[link.target]  += link.weight * inputColor[link.source].g;
                    blue[link.target]   += link.weight * inputColor[link.source].b;
                }
            }

            const float maxValue = values.empty() ? 0.0f : *std::max_element(values.begin(), values.end());

            for (uint32_t node = 0U; node < nodeCount; node++)
            {
                if ((maxValue > 0.0f) && (values[node] > 0.0f))
                {
                    const float brightness = std::sqrt(values[node] / maxValue) / values[node];

                    colors[node] = sf::Color(static_cast<uint8_t>(std::min(255.0f, red[node]   * brightness)),
                                             static_cast<uint8_t>(std::min(255.0f, green[node] * brightness)),
                                             static_cast<uint8_t>(std::min(255.0f, blue[node]  * brightness)));
                }
            }
            return colors;
        }
        case MAP_OUTPUT_REACH:
        {
            // Every output separately in its own colour, the colours add up
            std::vector<float> red(nodeCount, 0.0f);
            std::vector<float> green(nodeCount, 0.0f);
            std::vector<float> blue(nodeCount, 0.0f);
            std::vector<float> unusedInputs;

            for (uint32_t out = 0U; out < m_dataOutput.size(); out++)
            {
                const std::vector<float> reach    = BackwardReach(links, out, 1U, unusedInputs);
                const float              maxReach = reach.empty() ? 0.0f : *std::max_element(reach.begin(), reach.end());
                const sf::Color          color    = OutputColor(out);

                if (maxReach <= 0.0f)
                {
                    continue;
                }

                for (uint32_t node = 0U; node < nodeCount; node++)
                {
                    const float share = ReachShade(reach[node], maxReach);
                    red[node]   += share * color.r;
                    green[node] += share * color.g;
                    blue[node]  += share * color.b;
                }
            }

            for (uint32_t node = 0U; node < nodeCount; node++)
            {
                colors[node] = sf::Color(static_cast<uint8_t>(std::min(255.0f, red[node])),
                                         static_cast<uint8_t>(std::min(255.0f, green[node])),
                                         static_cast<uint8_t>(std::min(255.0f, blue[node])));
            }
            return colors;
        }
        case MAP_ACTIVITY:
        default:
        {
            for (uint32_t node = 0U; node < nodeCount; node++)
            {
                colors[node] = HeatColor(FiringRate(node) / FIRING_RATE_FULL);
            }
            return colors;
        }
    }
}

/*****************************************************************************/
/**
  * @brief Where the signal of the focused inputs spreads: direct weight, then
  *        m_reachSteps - 1 further steps through excitatory neurons, each
  *        counting REACH_DECAY less. outputReach gets the share per output
 **
******************************************************************************/
std::vector<float> DrawableSpikingNeuralNetwork::ForwardReach(const std::vector<Link>& links, const Focus& focus,
                                                              std::vector<float>& outputReach) const
{
    const uint32_t     nodeCount = GetNodeCount();
    const uint32_t     width     = m_CurrentSize.X();
    std::vector<float> step(nodeCount, 0.0f);
    std::vector<float> total(nodeCount, 0.0f);

    for (const Link& link : links)
    {
        if (link.fromInput && (link.source >= focus.start) && (link.source < focus.start + focus.count))
        {
            step[link.target] += link.weight;
        }
    }

    float factor = 1.0f;

    for (uint32_t s = 0U; s < m_reachSteps; s++)
    {
        for (uint32_t node = 0U; node < nodeCount; node++)
        {
            total[node] += factor * step[node];
        }

        if ((s + 1U) == m_reachSteps)
        {
            break;
        }

        // Inhibitory neurons stop the spread, they lower activity
        std::vector<float> next(nodeCount, 0.0f);
        for (const Link& link : links)
        {
            if ((link.fromInput == false) && (IsInhibitory(link.source, width) == false))
            {
                next[link.target] += link.weight * step[link.source];
            }
        }
        step.swap(next);
        factor *= REACH_DECAY;
    }

    outputReach.assign(m_dataOutput.size(), 0.0f);
    for (uint32_t out = 0U; (out < outputReach.size()) && (out < nodeCount); out++)
    {
        outputReach[out] = total[nodeCount - 1U - out];
    }

    return total;
}

/*****************************************************************************/
/**
  * @brief Which neurons feed the outputs outStart..: m_reachSteps steps back
  *        against the synapses from the output neurons (excitatory and
  *        inhibitory, both influence), each counting REACH_DECAY less.
  *        inputReach gets the influence of every input
 **
******************************************************************************/
std::vector<float> DrawableSpikingNeuralNetwork::BackwardReach(const std::vector<Link>& links, const uint32_t outStart,
                                                               const uint32_t outCount, std::vector<float>& inputReach) const
{
    const uint32_t     nodeCount = GetNodeCount();
    std::vector<float> step(nodeCount, 0.0f);
    std::vector<float> total(nodeCount, 0.0f);

    inputReach.assign(m_dataInput.size(), 0.0f);

    for (uint32_t out = outStart; (out < outStart + outCount) && (out < nodeCount); out++)
    {
        step[nodeCount - 1U - out] = 1.0f;
    }

    float factor = 1.0f;

    for (uint32_t s = 0U; s <= m_reachSteps; s++)
    {
        // The outputs themselves (step 0) are left out, they would outshine their feeders
        for (uint32_t node = 0U; (node < nodeCount) && (s > 0U); node++)
        {
            total[node] += factor * step[node];
        }

        if (s == m_reachSteps)
        {
            break;
        }

        factor *= REACH_DECAY;

        std::vector<float> next(nodeCount, 0.0f);
        for (const Link& link : links)
        {
            const float influence = link.weight * step[link.target];

            if (link.fromInput)
            {
                if (link.source < inputReach.size())
                {
                    inputReach[link.source] += factor * influence;
                }
            }
            else
            {
                next[link.source] += influence;
            }
        }
        step.swap(next);
    }

    return total;
}

/*****************************************************************************/
/**
  * @brief Slot of the input or output bar under the mouse, the name row
  *        selects the whole group
 **
******************************************************************************/
DrawableSpikingNeuralNetwork::Focus DrawableSpikingNeuralNetwork::PickSlot(const float pixelX, const float pixelY,
                                                                           const float width, const float height) const
{
    Focus focus;

    const bool inputLabel  = (pixelY >= 0.0f) && (pixelY < LABEL_HEIGHT);
    const bool inputSlot   = (pixelY >= LABEL_HEIGHT) && (pixelY < LABEL_HEIGHT + SLOT_HEIGHT);
    const bool outputSlot  = (pixelY >= height - LABEL_HEIGHT - SLOT_HEIGHT) && (pixelY < height - LABEL_HEIGHT);
    const bool outputLabel = (pixelY >= height - LABEL_HEIGHT) && (pixelY < height);

    if ((inputLabel || inputSlot || outputSlot || outputLabel) == false)
    {
        return focus;
    }

    const bool                       input  = inputLabel || inputSlot;
    const thrust::host_vector<float>& values = input ? m_dataInput : m_dataOutput;
    const SegmentLayouts layouts = LayoutSegments(input ? m_inputSegments : m_outputSegments, values.size(), width);

    for (const SegmentLayout& layout : layouts)
    {
        if ((pixelX < layout.x) || (pixelX >= layout.x + layout.width) || (layout.segment.count == 0U))
        {
            continue;
        }

        focus.side = input ? FocusSide::INPUT : FocusSide::OUTPUT;

        if (inputLabel || outputLabel)
        {
            focus.start = layout.segment.start;
            focus.count = layout.segment.count;
            focus.label = layout.segment.name + " (all " + utilities::math::IntToStr(layout.segment.count) + ")";
        }
        else
        {
            const float    slotWidth = layout.width / layout.segment.count;
            const uint32_t pos       = std::min(static_cast<uint32_t>((pixelX - layout.x) / slotWidth), layout.segment.count - 1U);
            const uint32_t index     = layout.segment.start + pos;
            const float    value     = (index < values.size()) ? values[index] : 0.0f;

            focus.start = index;
            focus.count = 1U;
            focus.label = (input ? InputLabel(index) : (layout.segment.name + "[" + SlotLabel(layout.segment, pos) + "]")) +
                          " = " + utilities::math::FloatToStr(value, "%1.3f");
        }
        break;
    }

    return focus;
}

/*****************************************************************************/
/**
  * @brief One square per node, inhibitory ones get a blue corner mark
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::DrawHeatMap(sf::RenderTarget& target, sf::RenderStates states, const ViewTransform& view,
                                               const std::vector<sf::Color>& colors) const
{
    const uint32_t     nodeCount = GetNodeCount();
    const float        cellSize  = CellSize(view);
    const float        markSize  = std::max(cellSize * 0.2f, 2.0f);
    const sf::Vector2f halfBox(cellSize * 0.5f, cellSize * 0.5f);
    const sf::Color    inhibitoryColor(80, 140, 255, 140);

    sf::VertexArray cells(sf::PrimitiveType::Triangles);
    sf::VertexArray marks(sf::PrimitiveType::Triangles);

    for (uint32_t node = 0U; node < nodeCount; node++)
    {
        const sf::Vector2f corner = ToScreen(view, NodePosition(node)) - halfBox;

        appendQuad(cells, corner, {cellSize, cellSize}, (node < colors.size()) ? colors[node] : sf::Color::Black);

        if (IsInhibitory(node, m_CurrentSize.X()))
        {
            appendQuad(marks, corner, {markSize, markSize}, inhibitoryColor);
        }
    }

    target.draw(cells, states);
    target.draw(marks, states);
}

/*****************************************************************************/
/**
  * @brief Outlines the slots of the opposite bar the focused slot is
  *        connected with, brighter for a larger share
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::DrawReachMarks(sf::RenderTarget& target, sf::RenderStates states, const SegmentLayouts& layouts,
                                                  const std::vector<float>& reach, const float barTop) const
{
    const float maxReach = reach.empty() ? 0.0f : *std::max_element(reach.begin(), reach.end());

    if (maxReach <= 0.0f)
    {
        return;
    }

    sf::VertexArray outlines(sf::PrimitiveType::Lines);

    for (const SegmentLayout& layout : layouts)
    {
        const float slotWidth = (layout.segment.count > 0U) ? (layout.width / layout.segment.count) : 0.0f;

        for (uint32_t pos = 0U; pos < layout.segment.count; pos++)
        {
            const uint32_t index = layout.segment.start + pos;
            const float    share = (index < reach.size()) ? (reach[index] / maxReach) : 0.0f;

            if (share < REACH_MARK)
            {
                continue;
            }

            const sf::Color    color(255, 255, 255, static_cast<uint8_t>(80.0f + 175.0f * share));
            const sf::Vector2f c[4] = { {layout.x + pos * slotWidth, barTop}, {layout.x + (pos + 1U) * slotWidth, barTop},
                                        {layout.x + (pos + 1U) * slotWidth, barTop + SLOT_HEIGHT}, {layout.x + pos * slotWidth, barTop + SLOT_HEIGHT} };

            for (uint32_t k = 0U; k < 4U; k++)
            {
                outlines.append({c[k], color});
                outlines.append({c[(k + 1U) % 4U], color});
            }
        }
    }

    target.draw(outlines, states);
}

/*****************************************************************************/
/**
  * @brief One colour per sense, the same in the bar and in the legend
 **
******************************************************************************/
sf::Color DrawableSpikingNeuralNetwork::SegmentColor(const std::string& name)
{
    if (name == "Vision")     { return sf::Color( 70, 130, 255); }
    if (name == "Energy")     { return sf::Color(255, 210,   0); }
    if (name == "Scent")      { return sf::Color( 60, 220,  90); }
    if (name == "Motor copy") { return sf::Color(230,  80, 230); }
    if (name == "Movement")   { return sf::Color(  0, 210, 210); }
    if (name == "Motor")      { return sf::Color(255, 120,  60); }
    if (name == "Danger")     { return sf::Color(255,  60,  60); }
    if (name == "Pain")       { return sf::Color(255, 150, 200); }
    if (name == "Mechanism")  { return sf::Color(230, 200,  60); }
    return sf::Color(160, 160, 160);
}

/*****************************************************************************/
/**
  * @brief Colour of the sense (input segment) an input value belongs to
 **
******************************************************************************/
sf::Color DrawableSpikingNeuralNetwork::SenseColor(const uint32_t input) const
{
    for (const Segment& segment : m_inputSegments)
    {
        if ((input >= segment.start) && (input < segment.start + segment.count))
        {
            return SegmentColor(segment.name);
        }
    }
    return SegmentColor("");
}

/*****************************************************************************/
/**
  * @brief Logarithmic 0..1 for the reach maps: influence falls fast with the
  *        synapse steps, a linear scale would show the nearest neurons only
 **
******************************************************************************/
float DrawableSpikingNeuralNetwork::ReachShade(const float value, const float maxValue)
{
    if ((maxValue <= 0.0f) || (value <= 0.0f))
    {
        return 0.0f;
    }

    return std::log1p(REACH_RANGE * value / maxValue) / std::log1p(REACH_RANGE);
}

/*****************************************************************************/
/**
  * @brief Black, red, yellow, white for 0..1
 **
******************************************************************************/
sf::Color DrawableSpikingNeuralNetwork::HeatColor(const float value)
{
    const float v = std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : 0.0f;

    const uint8_t red   = static_cast<uint8_t>(255.0f * std::min(1.0f, v * 3.0f));
    const uint8_t green = static_cast<uint8_t>(255.0f * std::clamp(v * 3.0f - 1.0f, 0.0f, 1.0f));
    const uint8_t blue  = static_cast<uint8_t>(255.0f * std::clamp(v * 3.0f - 2.0f, 0.0f, 1.0f));

    return sf::Color(red, green, blue);
}

/*****************************************************************************/
/**
  * @brief Returns list of (name, value) rows describing the node
 **
******************************************************************************/
DrawableSpikingNeuralNetwork::BlockInfo DrawableSpikingNeuralNetwork::GetBlockInfo(int32_t nodeId) const
{
    BlockInfo retInfo;

    if (IsValidNode(nodeId) == false)
    {
        return retInfo;
    }

    const uint32_t     node     = static_cast<uint32_t>(nodeId);
    const sf::Vector2f position = NodePosition(node);

    retInfo.push_back(std::make_tuple("Node:", "#" + utilities::math::IntToStr(node)));
    retInfo.push_back(std::make_tuple("Position:",
        "(" + utilities::math::FloatToStr(position.x, "%2.2f") + "," +
              utilities::math::FloatToStr(position.y, "%2.2f") + ")"));

    if (node < m_Output.size())
    {
        retInfo.push_back(std::make_tuple("Output:", utilities::math::IntToHex(m_Output[node])));
    }
    if (node < m_IntegrateLevel.size())
    {
        retInfo.push_back(std::make_tuple("Level:", utilities::math::FloatToStr(m_IntegrateLevel[node], "%2.3f")));
    }
    if (node < m_IntegrateThreshold.size())
    {
        retInfo.push_back(std::make_tuple("Threshold:", utilities::math::FloatToStr(m_IntegrateThreshold[node], "%2.3f")));
    }

    retInfo.push_back(std::make_tuple("Synapses:", "value : source w= d="));

    const thrust::host_vector<float>& synapseLinkVector   = SynapseLink.GetConstValue();
    const thrust::host_vector<float>& synapseWeightVector = SynapseWeight.GetConstValue();
    const uint32_t synapseSize = GetSynapseSize();
    const uint32_t nodeCount   = GetNodeCount();

    for (uint32_t n = 0U; n < synapseSize; n++)
    {
        const uint32_t synapseIndex = node * synapseSize + n;

        if (synapseIndex >= synapseLinkVector.size() || synapseIndex >= synapseWeightVector.size())
        {
            break;
        }

        const float linkValue   = synapseLinkVector[synapseIndex];
        const float weightValue = synapseWeightVector[synapseIndex];

        if (weightValue <= 0.0f)
        {
            continue;
        }

        const std::string weightText = " w=" + utilities::math::FloatToStr(weightValue, "%2.3f");
        std::string linkText;
        std::string valueText;

        if (linkValue > 0.0f)
        {
            // Integer part is the source node, fractional part encodes its output bit position
            double intpart;
            const double fracpart = std::modf(linkValue, &intpart);
            const uint32_t linkNode = static_cast<uint32_t>(intpart);

            if (linkNode >= nodeCount || linkNode >= m_Output.size())
            {
                continue;
            }

            const uint8_t bitPos = static_cast<uint8_t>(std::min(63.0, 64.0 * fracpart));
            const bool    bitSet = (m_Output[linkNode] & (static_cast<uint64_t>(1U) << bitPos)) != 0U;

            linkText  = "#" + utilities::math::IntToStr(linkNode) + weightText +
                        " d=" + utilities::math::FloatToStr(NodeDistance(node, linkNode), "%2.2f");
            valueText = utilities::math::FloatToStr(bitSet ? 1.0f : 0.0f, "%2.3f") + " :";
        }
        else if (linkValue < 0.0f)
        {
            const uint32_t inPos = static_cast<uint32_t>(std::fabs(linkValue));
            const float    value = (inPos < m_dataInput.size()) ? m_dataInput[inPos] : 0.0f;

            linkText  = InputLabel(inPos) + weightText;
            valueText = utilities::math::FloatToStr(value, "%2.3f") + " :";
        }
        else
        {
            break;
        }

        retInfo.push_back(std::make_tuple(valueText, linkText));
    }

    return retInfo;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
codeframe::Point2D<unsigned int> DrawableSpikingNeuralNetwork::OffsetToCoordinate(const uint32_t offset) const
{
    codeframe::Point2D<unsigned int> retValue;

    if (m_CurrentSize.X() == 0U)
    {
        return retValue;
    }

    retValue.SetX(offset % m_CurrentSize.X());
    retValue.SetY(offset / m_CurrentSize.X());
    return retValue;
}
