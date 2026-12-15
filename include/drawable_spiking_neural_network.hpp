#ifndef DRAWABLE_SPIKING_NEURAL_NETWORK_HPP
#define DRAWABLE_SPIKING_NEURAL_NETWORK_HPP

#include "drawable_object.hpp"
#include "selectable_element.hpp"
#include "spiking_neural_network.hpp"

#include <string>
#include <vector>

/*****************************************************************************/
/**
  * @brief Draws the network as a set of nodes placed in model space.
  *
  * Nodes are identified by their index (offset). Every node has a position in
  * model space (NodePosition). Today the positions come from the grid
  * (neighbour distance = 1.0), later they can come from an arbitrary mesh.
  * Drawing, mouse picking and synapse distances all use NodePosition, so only
  * that function has to change when the topology changes.
  *
  * Inputs are drawn on top grouped by sense, outputs at the bottom connected
  * to the output (motor) neurons.
 **
******************************************************************************/
class DrawableSpikingNeuralNetwork : public SpikingNeuralNetwork, public DrawableObject, public SelectableElement
{
    public:
        using BlockInfo = std::vector<std::tuple<std::string, std::string>>;

        // Part of the input or output vector that belongs to one layer (sense, muscle)
        struct Segment
        {
            std::string name;
            uint32_t    start = 0U;
            uint32_t    count = 0U;
        };
        using Segments = std::vector<Segment>;

        enum ConnectionView
        {
            VIEW_DENSITY = 0,   ///< All synapses faint and additive, pathways glow
            VIEW_ALL_LINES,     ///< Every synapse, colour by weight
            VIEW_HOVERED,       ///< Only synapses of the hovered (or selected) neuron
            VIEW_STRONG,        ///< Only strong or consolidated synapses
            VIEW_CNT
        };

                 DrawableSpikingNeuralNetwork(const std::string& name, ObjectNode* parent);
        virtual ~DrawableSpikingNeuralNetwork();

        void Prepare(const thrust::host_vector<float>& dataInput, const uint32_t outputCount,
                     const std::vector<SnnPortDesc>& ports) override;
        void Finish(thrust::host_vector<float>& dataOutput) override;
        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;

        void    OnHover(int32_t nodeId) override;
        void    OnHoverPixels(float pixelX, float pixelY, float width, float height);
        int32_t GetHovered() const;

        void      Select(int32_t nodeId);
        bool      IsValidNode(int32_t nodeId) const;
        uint32_t  GetNodeCount() const;
        BlockInfo GetBlockInfo(int32_t nodeId) const;

        sf::Vector2f NodePosition(uint32_t nodeId) const;
        float        NodeDistance(uint32_t nodeA, uint32_t nodeB) const;

        void            SetConnectionView(const int view);
        void            SetInputSegments(const Segments& segments)  { m_inputSegments  = segments; }
        void            SetOutputSegments(const Segments& segments) { m_outputSegments = segments; }
        const Segments& GetInputSegments() const  { return m_inputSegments; }
        const Segments& GetOutputSegments() const { return m_outputSegments; }

        static sf::Color SegmentColor(const std::string& name);
        static sf::Color HeatColor(const float value);

    private:
        static constexpr float NODE_BOX_SIZE      = 10.0f;
        static constexpr float SLOT_HEIGHT        = 10.0f;  // input / output value bar
        static constexpr float LABEL_HEIGHT       = 12.0f;  // group name row above inputs, below outputs
        static constexpr float MIN_SEGMENT_WIDTH  = 28.0f;  // small groups (energy) stay visible
        static constexpr float VIEW_MARGIN        = 10.0f;  // pixels around the node cloud
        static constexpr float PICK_RADIUS        = 10.0f;  // pixels from node center
        static constexpr float FIRING_RATE_FULL   = 0.25f;  // rate shown as hottest, refractory limits it
        static constexpr float DENSITY_ALPHA      = 50.0f;  // alpha per unit weight in the density view
        static constexpr float STRONG_WEIGHT      = 0.3f;
        static constexpr float STRONG_STABILITY   = 0.5f;

        // Maps model space positions to screen pixels (uniform scale, so distances are kept)
        struct ViewTransform
        {
            bool         valid  = false;
            float        scale  = 1.0f;
            sf::Vector2f modelMin;
            sf::Vector2f screenOrigin;
        };

        // Horizontal placement of one segment in the input or output bar
        struct SegmentLayout
        {
            Segment segment;
            float   x     = 0.0f;
            float   width = 0.0f;
        };
        using SegmentLayouts = std::vector<SegmentLayout>;

        ViewTransform GetView(float width, float height) const;
        sf::Vector2f  ToScreen(const ViewTransform& view, const sf::Vector2f& modelPos) const;
        int32_t       PickNode(const ViewTransform& view, const sf::Vector2f& screenPos) const;

        SegmentLayouts LayoutSegments(const Segments& segments, const uint32_t total, const float width) const;
        float          SlotX(const SegmentLayouts& layouts, const uint32_t index) const;
        float          FiringRate(const uint32_t node) const;
        std::string    InputLabel(const uint32_t index) const;
        static std::string SlotLabel(const Segment& segment, const uint32_t pos);

        void DrawBar(sf::RenderTarget& target, sf::RenderStates states, const SegmentLayouts& layouts,
                     const thrust::host_vector<float>& values, const float barTop, const float labelTop, const bool slotLabels) const;
        void DrawConnections(sf::RenderTarget& target, sf::RenderStates states, const ViewTransform& view,
                             const SegmentLayouts& inputLayouts) const;

        int32_t m_selected = NO_NODE;
        int32_t m_hovered  = NO_NODE;
        int     m_connectionView = VIEW_DENSITY;

        uint32_t GetSynapseSize() const { return m_Synapse.Size; }
        codeframe::Point2D<unsigned int> OffsetToCoordinate(const uint32_t offset) const;

        thrust::host_vector<float> m_dataInput;
        thrust::host_vector<float> m_dataOutput;
        Segments                   m_inputSegments;
        Segments                   m_outputSegments;
};

#endif // DRAWABLE_SPIKING_NEURAL_NETWORK_HPP
