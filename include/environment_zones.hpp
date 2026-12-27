#ifndef ENVIRONMENT_ZONES_HPP_INCLUDED
#define ENVIRONMENT_ZONES_HPP_INCLUDED

#include <sigslot.h>
#include <serializable_object.hpp>
#include <serializable_object_container.hpp>
#include <extpoint2d.hpp>

#include <SFML/Graphics/VertexArray.hpp>

#include <random>
#include <vector>

#include "drawable_object.hpp"
#include "hazard.hpp"
#include "zone_shape.hpp"

class EntityFactory;

/*****************************************************************************/
/**
  * @brief Difficulty zones: closed shapes (ZoneShape) with a level. Level 0
  *        (and everywhere outside the shapes) is safe and poor, every level
  *        higher gives more energy per meal and has more and stronger hazards.
  *        The level settings below scale with the level, a new shape of a
  *        higher level needs no other setting.
 **
******************************************************************************/
class EnvironmentZones : public codeframe::ObjectContainer, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "EnvironmentZones" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
                 EnvironmentZones( const std::string& name, ObjectNode* parent );
        virtual ~EnvironmentZones() = default;

        codeframe::Property<bool > Enabled;
        codeframe::Property<bool > DrawZones;
        codeframe::Property<float> FoodScale;
        codeframe::Property<float> HazardCoverage;
        codeframe::Property<float> HazardGrowth;
        codeframe::Property<float> HazardDamage;
        codeframe::Property<float> DamageScale;
        codeframe::Property<int  > HazardRadius;
        codeframe::Property<int  > HazardLifetime;
        codeframe::Property<bool > HazardsDrift;
        codeframe::Property<float> DriftSpeed;
        codeframe::Property<int  > DriftRadius;

        // New shape: a square of the level around the point
        smart_ptr<ZoneShape> CreateShape( const sf::Vector2f& center, const int level );
        smart_ptr<ZoneShape> GetShape( const unsigned int index );

        // Level of a place: the highest shape containing it, 0 outside all or when off
        uint32_t ZoneOf( const float x, const float y ) const;

        // Highest level + 1, at least 1
        uint32_t Zones() const;

        // Energy of a meal is multiplied by this, 1 at level 0 and when the zones are off
        float FoodFactor( const float x, const float y ) const;

        // Uniform by area over all shapes, false when there is none
        bool RandomPointInside( std::mt19937& generator, codeframe::Point2D<int>& point ) const;

        // Uniform by area over the shapes of one level, false when there is none
        bool RandomPointOfLevel( const uint32_t level, std::mt19937& generator, codeframe::Point2D<int>& point ) const;

        // Valid shapes read by the last Refresh, a place inside one of them (where its level counts)
        uint32_t ShapeCount() const { return (uint32_t)m_shapes.size(); }
        const ZoneShape* ShapeAt( const uint32_t index ) const;
        bool RandomPointInShapeAt( const uint32_t index, std::mt19937& generator, codeframe::Point2D<int>& point ) const;
        // The place is inside the shape and the level of the shape counts there
        bool IsInShapeAt( const uint32_t index, const float x, const float y ) const;

        // Shapes read again, tint and hazards placed again when they changed. Every
        // frame (editing while paused) and by Update
        void Refresh();

        // Once per step, outside the Box2D step: map after shape changes,
        // hazard count, damage and moves, creature statistics
        void Update( EntityFactory& creatures );

        // Creatures per level in the last step
        const std::vector<uint32_t>& GetCreatureCounts() const { return m_creatureCounts; }

        uint32_t GetHazardCount() const { return (uint32_t)m_hazards.size(); }

        void draw( sf::RenderTarget& target, sf::RenderStates states ) const override;

        signal1< smart_ptr<ConstElement> > signalElementAdd;
        signal1< smart_ptr<ConstElement> > signalElementDel;

    protected:
        smart_ptr<codeframe::Object> Create(
                                             const std::string& className,
                                             const std::string& objName,
                                             const std::vector<codeframe::VariantValue>& params = std::vector<codeframe::VariantValue>()
                                           );

    private:
        static constexpr float    CELL_SIZE   = 10.0F;   ///< Floor tint grid, pixels
        static constexpr uint32_t CELLS_MAX   = 400000U; ///< Grid limit for very large shapes
        static constexpr uint32_t HAZARDS_MAX = 500U;    ///< Safety limit over all shapes
        static constexpr uint32_t LEVELS_MAX  = 16U;

        struct ShapeInfo
        {
            smart_ptr<ZoneShape> shape;
            uint32_t             level;
            float                hazards;   ///< Coverage multiplier of the shape
            float                area;
        };

        std::vector<ShapeInfo> Shapes() const;
        uint32_t LevelOfShape( const ZoneShape& shape ) const;
        float    LevelScale( const float base, const float scale, const uint32_t level ) const;
        int      RandomLife();
        uint64_t Signature() const;
        bool     RandomPointInShape( const ZoneShape& shape, const uint32_t level, std::mt19937& generator, codeframe::Point2D<int>& point ) const;

        void BuildOverlay();
        void AddHazard( const size_t shapeIndex, const ShapeInfo& info );
        void RemoveAllHazards();
        void CountCreatures( EntityFactory& creatures );

        struct HazardSlot
        {
            smart_ptr<Hazard> hazard;
            size_t            shapeIndex;
        };

        std::vector<ShapeInfo>   m_shapes;      ///< Valid shapes, read again by Refresh
        std::vector<HazardSlot>  m_hazards;
        std::vector<uint32_t>    m_creatureCounts;
        std::mt19937             m_generator;
        uint64_t                 m_signature;   ///< Shapes and settings the hazards were placed for
        sf::VertexArray          m_overlay;
        sf::VertexArray          m_outlines;
};

#endif // ENVIRONMENT_ZONES_HPP_INCLUDED
