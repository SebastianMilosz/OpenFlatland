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
  * @brief
 **
******************************************************************************/
void DrawableSpikingNeuralNetwork::OnHover(int32_t nodeId)
{
    m_hovered = IsValidNode(nodeId) ? nodeId : NO_NODE;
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

    const float extentX = maxPos.x - minPos.x;
    const float extentY = maxPos.y - minPos.y;

    // Uniform scale so on-screen distances stay proportional to model distances
    float scale = std::numeric_limits<float>::max();
    if (extentX > 0.0f) { scale = std::min(scale, areaWidth  / extentX); }
    if (extentY > 0.0f) { scale = std::min(scale, areaHeight / extentY); }
    if (scale == std::numeric_limits<float>::max()) { scale = 1.0f; } // single node

    // Center the node cloud inside the area
    view.scale        = scale;
    view.modelMin     = minPos;
    view.screenOrigin = {VIEW_MARGIN + (areaWidth  - extentX * scale) * 0.5f,
                         areaTop     + (areaHeight - extentY * scale) * 0.5f};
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
    int32_t bestNode = NO_NODE;
    float   bestDist2 = PICK_RADIUS * PICK_RADIUS;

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
    const ViewTransform view = GetView(width, height);

    if (view.valid == false)
    {
        OnHover(NO_NODE);
        return;
    }

    OnHover(PickNode(view, {pixelX, pixelY}));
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

    DrawConnections(target, states, view, inputLayouts);

    const uint32_t     nodeCount = GetNodeCount();
    const sf::Vector2f halfBox(NODE_BOX_SIZE * 0.5f, NODE_BOX_SIZE * 0.5f);

    // Nodes, fill is the firing rate over the spike history
    sf::VertexArray nodeBoxes(sf::PrimitiveType::Triangles);
    sf::VertexArray nodeOutlines(sf::PrimitiveType::Lines);

    for (uint32_t node = 0U; node < nodeCount; node++)
    {
        const sf::Vector2f center = ToScreen(view, NodePosition(node));
        const sf::Vector2f corner = center - halfBox;

        appendQuad(nodeBoxes, corner, {NODE_BOX_SIZE, NODE_BOX_SIZE}, HeatColor(FiringRate(node) / FIRING_RATE_FULL));

        // Inhibitory neurons are outlined blue
        if (IsInhibitory(node, m_CurrentSize.X()))
        {
            const sf::Color blue(80, 140, 255);
            const sf::Vector2f c[4] = { corner, corner + sf::Vector2f(NODE_BOX_SIZE, 0.0f),
                                        corner + sf::Vector2f(NODE_BOX_SIZE, NODE_BOX_SIZE), corner + sf::Vector2f(0.0f, NODE_BOX_SIZE) };
            for (uint32_t k = 0U; k < 4U; k++)
            {
                nodeOutlines.append({c[k], blue});
                nodeOutlines.append({c[(k + 1U) % 4U], blue});
            }
        }
    }

    target.draw(nodeBoxes, states);
    target.draw(nodeOutlines, states);

    // Output neurons are the last ones of the pool, connected to their output slot
    sf::RectangleShape overlay;
    overlay.setSize({NODE_BOX_SIZE, NODE_BOX_SIZE});
    overlay.setFillColor(sf::Color::Transparent);

    sf::Text label(FontFactory::GetFont(), "", 10U);
    sf::VertexArray outputLines(sf::PrimitiveType::Lines);

    for (const SegmentLayout& layout : outputLayouts)
    {
        const sf::Color color = SegmentColor(layout.segment.name);

        for (uint32_t pos = 0U; pos < layout.segment.count; pos++)
        {
            const uint32_t outIndex = layout.segment.start + pos;

            if (outIndex >= nodeCount)
            {
                continue;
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
            label.setPosition(center + sf::Vector2f(NODE_BOX_SIZE * 0.5f + 2.0f, -NODE_BOX_SIZE));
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
    const sf::Color senseColor     (80, 255, 120);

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

            const float link   = m_Synapse.Link[idx];
            const float weight = m_Synapse.Weight[idx];
            const float stable = (idx < m_Synapse.Stability.size()) ? m_Synapse.Stability[idx] : 0.0f;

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
                const uint32_t inPos = static_cast<uint32_t>(std::fabs(link));
                sourcePoint = { SlotX(inputLayouts, inPos), LABEL_HEIGHT + SLOT_HEIGHT };
                color       = senseColor;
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
                    color   = incoming ? senseColor : excitatoryColor;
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
    return sf::Color(160, 160, 160);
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
