#ifndef WORLD_H
#define WORLD_H

#include <box2d/box2d.h>
#include <SFML/Graphics.hpp>
#include <serializable_object.hpp>

#include "entity.hpp"
#include "const_element.hpp"
#include "energy_point.hpp"
#include "drawable_object.hpp"

#include <vector>

class World : public codeframe::Object, public DrawableObject
{
        CODEFRAME_META_CLASS_NAME( "World" );
        CODEFRAME_META_BUILD_TYPE( codeframe::STATIC );

    public:
                 World( const std::string& name, ObjectNode* parent );
        virtual ~World() = default;

        codeframe::Property<bool > ScentBlockedByWalls;
        codeframe::Property<bool > DrawScentSensors;
        codeframe::Property<bool > DrawScentMap;
        codeframe::Property<float> ScentMapRange;

        void AddShell( smart_ptr<Entity>       entity );
		void DelShell( smart_ptr<Entity>       entity );
        void AddConst( smart_ptr<ConstElement> constElement );
        void DelConst( smart_ptr<ConstElement> constElement );

        bool PhysisStep(sf::RenderWindow& window);

        void draw(sf::RenderTarget& target, sf::RenderStates states) const override;
        void synchronize();

        EntityShell* MouseDown(const float x, const float y); // picked creature or nullptr

        // No solid body (wall, plant, creature, part) within the radius of the place [px]
        bool IsFree(const float x, const float y, const float radius) const;

        // Center of the nearest creature within the radius [px], false when there is none
        bool NearestCreature(const float x, const float y, const float radius, sf::Vector2f& position) const;

        // Fast speeds: senses run in parallel even for a few creatures (see SENSES_PARALLEL_CREATURES)
        void SetParallel(const bool parallel) { m_parallel = parallel; }
        void MouseUp(const float x, const float y);
        void MouseMove(const float x, const float y);

    protected:

    private:
        b2Body* GetBodyAtMouse(const float x, const float y);
        void DestroyBody( PhysicsBody::sDescriptor& desc );
        void CalculateRays();
        void CalculateScent( const std::vector<b2Body*>& creatures, const bool parallel );

        struct ScentSource
        {
            b2Vec2 position; // pixels
            float  strength;
        };

        // Every body that smells: fruit, energy points, critters
        void CollectScentSources( std::vector<ScentSource>& sources ) const;

        // A wall or a moving part between the two places [px]
        bool ScentBlocked( const b2Vec2& from, const b2Vec2& to ) const;

        // Debug views: the two scent sensors of every creature, the scent of the world
        void DrawSensors( sf::RenderTarget& target ) const;
        void DrawScentField( sf::RenderTarget& target ) const;
        void BuildScentField() const;

        // Rays and scent run in parallel at every speed from this many creatures,
        // one step of them is milliseconds of work, far more than waking the threads
        static constexpr int SENSES_PARALLEL_CREATURES = 8;

        static constexpr float SCENT_MAP_CELL    = 30.0F;  ///< Pixels between two map points, colours blend between them
        static constexpr int   SCENT_MAP_REFRESH = 10;     ///< Frames between two map calculations
        static constexpr float SCENT_MAP_FOLLOW  = 0.35F;  ///< Share of a change shown per calculation, the map fades smoothly
        static constexpr float SCENT_MAP_SKIP    = 0.01F;  ///< A source weaker than this at a point is skipped (no wall check)
        static constexpr float SCENT_SHOWN_FULL  = 1.0F;   ///< Scent drawn at full brightness, the colour is proportional below it

        mutable sf::VertexArray      m_scentField;
        mutable int                  m_scentFieldAge = SCENT_MAP_REFRESH;
        mutable std::vector<float>   m_scentPoints;              ///< Shown scent at the map points, row by row
        mutable int                  m_scentColumns  = 0;
        mutable int                  m_scentRows     = 0;
        mutable b2Vec2               m_scentOrigin   = b2Vec2( 0.0F, 0.0F );

        b2Body*         m_GroundBody;
        b2MouseJoint*   m_MouseJoint;
        b2MouseJointDef m_JointDef;
        b2Vec2          m_Gravity;
        b2World         m_World;
        bool            m_parallel = false;
};

#endif // WORLD_H
