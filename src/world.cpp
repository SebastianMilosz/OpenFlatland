#include "world.hpp"
#include "performance_logger.hpp"
#include "performance_application_def.hpp"
#include "const_element_line.hpp"
#include "mechanism.hpp"

#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <vector>
#include <omp.h>

#include <utilities/LoggerUtilities.h>

/*****************************************************************************/
/**
  * @brief Ray from a creature to an energy source, the walls and the moving
  *        parts (gates, doors, sweepers, boulders) block it. Food, plants,
  *        critters, drifting hazards and creatures do not: the ray ends on the
  *        source itself
 **
******************************************************************************/
class WallBlockCallback : public b2RayCastCallback
{
public:
    WallBlockCallback() :
        m_blocked( false )
    {
    }

    float ReportFixture( b2Fixture* fixture, const b2Vec2& point, const b2Vec2& normal, float fraction ) override
    {
        const PhysicsBody* physicsBody = static_cast<const PhysicsBody*>( fixture->GetBody()->GetUserData() );

        const bool wall = (dynamic_cast<const ConstElementLine*>( physicsBody ) != nullptr) ||
                          (dynamic_cast<const Mechanism*>( physicsBody ) != nullptr);

        if ( (fixture->IsSensor() == false) && wall )
        {
            m_blocked = true;
            return 0.0F; // terminate, one wall is enough
        }

        return -1.0F; // ignore creatures and energy sources
    }

    bool IsBlocked() const { return m_blocked; }

private:
    bool m_blocked;
};

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
class QueryCallback : public b2QueryCallback
{
public:
   QueryCallback( const b2Vec2& point )
   {
      m_point = point;
      m_fixture = nullptr;
   }

   bool ReportFixture( b2Fixture* fixture )
   {
      b2Body* body = fixture->GetBody();

      // Creatures only, boulders are dynamic too
      if ((body->GetType() == b2_dynamicBody) &&
          (dynamic_cast<EntityShell*>( static_cast<PhysicsBody*>( body->GetUserData() ) ) != nullptr))
      {
         if ( fixture->TestPoint(m_point) )
         {
            m_fixture = fixture;

            // We are done, terminate the query.
            return false;
         }
      }
      // Continue the query.
      return true;
   }
   b2Vec2 m_point;
   b2Fixture* m_fixture;
};

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
World::World( const std::string& name, ObjectNode* parent ) :
    Object( name, parent ),
    ScentBlockedByWalls( this, "ScentBlockedByWalls", true, codeframe::cPropertyInfo().Kind( codeframe::KIND_LOGIC ).Description("Walls stop the scent of energy sources") ),
    DrawScentSensors   ( this, "DrawScentSensors"   , false, codeframe::cPropertyInfo().Kind( codeframe::KIND_LOGIC ).Description("Show the two scent sensors of every creature, brighter the more they smell") ),
    DrawScentMap       ( this, "DrawScentMap"       , false, codeframe::cPropertyInfo().Kind( codeframe::KIND_LOGIC ).Description("Show the scent of food over the world (green glow, walls block it), recalculated twice a second") ),
    ScentMapRange      ( this, "ScentMapRange"      , 150.0F, codeframe::cPropertyInfo().Kind( codeframe::KIND_REAL ).Description("Scent range [px] of the map, every creature smells with its own range (gene)") ),
    m_GroundBody( nullptr ),
    m_MouseJoint( nullptr ),
    m_Gravity( 0.f, 0.f ),
    m_World( m_Gravity )
{
    b2BodyDef groundBodyDef;
    groundBodyDef.position.Set(0, 0); // bottom-left corner
    m_GroundBody = m_World.CreateBody( &groundBodyDef );

    m_JointDef.bodyA = m_GroundBody;
    m_JointDef.bodyB = nullptr;

    m_JointDef.target.Set( 0.5f, 24.f );

    m_JointDef.maxForce = 0.5f;

    m_JointDef.frequencyHz = 4.0f;
    m_JointDef.dampingRatio = 0.5f;

    PERFORMANCE_ADD( PERFORMANCE_BOX2D_ONLY_PHYSIC_SYM, "Box2d physic" );
    PERFORMANCE_ADD( PERFORMANCE_BOX2D_RAYS_CAST,       "Box2d rays" );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::AddShell( smart_ptr<Entity> entity )
{
    PhysicsBody::sDescriptor& desc = entity->GetDescriptor();

    b2Body* body = m_World.CreateBody( &desc.BodyDef );

    if ( (b2Body*)nullptr != body )
    {
        body->CreateFixture( &desc.FixtureDef );
        desc.Body = body;
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::DelShell( smart_ptr<Entity> entity )
{
    DestroyBody( entity->GetDescriptor() );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::DelConst( smart_ptr<ConstElement> constElement )
{
    DestroyBody( constElement->GetDescriptor() );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::DestroyBody( PhysicsBody::sDescriptor& desc )
{
    if ( (b2Body*)nullptr == desc.Body )
    {
        return;
    }

    // Box2D destroys joints of the body, do not keep a dangling mouse joint
    if ( m_MouseJoint && m_MouseJoint->GetBodyB() == desc.Body )
    {
        m_World.DestroyJoint( m_MouseJoint );
        m_MouseJoint = nullptr;
    }

    m_World.DestroyBody( desc.Body );
    desc.Body = nullptr;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::AddConst( smart_ptr<ConstElement> constElement )
{
    PhysicsBody::sDescriptor& desc = constElement->GetDescriptor();

    b2Body* body = m_World.CreateBody( &desc.BodyDef );

    if ( (b2Body*)nullptr != body )
    {
        body->CreateFixture( &desc.FixtureDef );
        desc.Body = body;
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool World::PhysisStep(sf::RenderWindow& window)
{
    PERFORMANCE_ENTER( PERFORMANCE_BOX2D_ONLY_PHYSIC_SYM );

    m_World.Step(1/60.f, 8, 3);

    PERFORMANCE_LEAVE( PERFORMANCE_BOX2D_ONLY_PHYSIC_SYM );

    PERFORMANCE_ENTER( PERFORMANCE_BOX2D_RAYS_CAST );

    CalculateRays();

    PERFORMANCE_LEAVE( PERFORMANCE_BOX2D_RAYS_CAST );

    return true;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::draw(sf::RenderTarget& target, sf::RenderStates states) const
{
    for ( const b2Body* BodyIterator = m_World.GetBodyList(); BodyIterator != nullptr; BodyIterator = BodyIterator->GetNext() )
    {
        const PhysicsBody* physicsBody = static_cast<const PhysicsBody*>( BodyIterator->GetUserData() );

        if ( (PhysicsBody*)nullptr != physicsBody )
        {
            const DrawableObject* drawableBody = dynamic_cast<const DrawableObject*>(physicsBody);
            if ((DrawableObject*)nullptr != drawableBody)
            {
                drawableBody->draw(target, sf::RenderStates::Default);
            }
        }
    }

    if ( (bool)DrawScentMap.GetConstValue() == true )
    {
        DrawScentField( target );
    }
    if ( (bool)DrawScentSensors.GetConstValue() == true )
    {
        DrawSensors( target );
    }
}

/*****************************************************************************/
/**
  * @brief Two dots in front of every creature, green and brighter the more
  *        the sensor smells. Small scent stays visible (scaled v / (v + half))
 **
******************************************************************************/
void World::DrawSensors( sf::RenderTarget& target ) const
{
    static constexpr float DOT_RADIUS = 3.0F;

    sf::CircleShape dot( DOT_RADIUS );
    dot.setOrigin( { DOT_RADIUS, DOT_RADIUS } );

    for ( const b2Body* BodyIterator = m_World.GetBodyList(); BodyIterator != nullptr; BodyIterator = BodyIterator->GetNext() )
    {
        const Entity* entity = dynamic_cast<const Entity*>( static_cast<const PhysicsBody*>( BodyIterator->GetUserData() ) );

        if ( (const Entity*)nullptr == entity )
        {
            continue;
        }

        Entity&      creature = const_cast<Entity&>( *entity );
        EntityScent& scent    = creature.Scent();

        const float  values[2] = { scent.GetLeft(), scent.GetRight() };
        const b2Vec2 points[2] = { scent.GetSensorLeft(), scent.GetSensorRight() };

        for ( int side = 0; side < 2; side++ )
        {
            const float shown = std::clamp( values[side] / SCENT_SHOWN_FULL, 0.0F, 1.0F );

            dot.setPosition( { points[side].x, points[side].y } );
            dot.setFillColor( sf::Color( 40, (uint8_t)(80.0F + 175.0F * shown), 40, (uint8_t)(60.0F + 195.0F * shown) ) );
            target.draw( dot );
        }
    }
}

/*****************************************************************************/
/**
  * @brief Scent map: recalculated every SCENT_MAP_REFRESH frames, drawn every frame
 **
******************************************************************************/
void World::DrawScentField( sf::RenderTarget& target ) const
{
    if ( ++m_scentFieldAge >= SCENT_MAP_REFRESH )
    {
        m_scentFieldAge = 0;
        BuildScentField();
    }
    target.draw( m_scentField );
}

/*****************************************************************************/
/**
  * @brief Scent of every food source at the cell centers of a grid over the
  *        walls, with the same falloff and wall blocking as the creatures smell
 **
******************************************************************************/
void World::BuildScentField() const
{
    m_scentField.clear();
    m_scentField.setPrimitiveType( sf::PrimitiveType::Triangles );

    // Extent of the world from the walls
    b2AABB bounds;
    bool   any = false;

    for ( const b2Body* BodyIterator = m_World.GetBodyList(); BodyIterator != nullptr; BodyIterator = BodyIterator->GetNext() )
    {
        if ( dynamic_cast<const ConstElementLine*>( static_cast<const PhysicsBody*>( BodyIterator->GetUserData() ) ) == nullptr )
        {
            continue;
        }
        for ( const b2Fixture* fixture = BodyIterator->GetFixtureList(); fixture != nullptr; fixture = fixture->GetNext() )
        {
            b2AABB box;
            fixture->GetShape()->ComputeAABB( &box, BodyIterator->GetTransform(), 0 );
            bounds = any ? b2AABB{ b2Min( bounds.lowerBound, box.lowerBound ), b2Max( bounds.upperBound, box.upperBound ) } : box;
            any    = true;
        }
    }

    if ( any == false )
    {
        return;
    }

    std::vector<ScentSource> sources;
    CollectScentSources( sources );

    const float  range = std::max( (float)ScentMapRange.GetConstValue(), 1.0F );
    const b2Vec2 low   = PhysicsBody::sDescriptor::Meters2Pixels( bounds.lowerBound );
    const b2Vec2 high  = PhysicsBody::sDescriptor::Meters2Pixels( bounds.upperBound );

    // Scent at the grid points, faded toward the new value: the map changes smoothly
    const int columns = (int)std::ceil( (high.x - low.x) / SCENT_MAP_CELL ) + 1;
    const int rows    = (int)std::ceil( (high.y - low.y) / SCENT_MAP_CELL ) + 1;
    const bool fresh  = (columns != m_scentColumns) || (rows != m_scentRows) || ((low - m_scentOrigin).LengthSquared() > 1.0F);

    if ( fresh == true )
    {
        m_scentPoints.assign( (size_t)(columns * rows), 0.0F );
        m_scentColumns = columns;
        m_scentRows    = rows;
        m_scentOrigin  = low;
    }

    for ( int row = 0; row < rows; row++ )
    {
        for ( int column = 0; column < columns; column++ )
        {
            const b2Vec2 point( low.x + (float)column * SCENT_MAP_CELL, low.y + (float)row * SCENT_MAP_CELL );
            float        total = 0.0F;

            for ( const ScentSource& source : sources )
            {
                const float value = source.strength * std::exp( -(point - source.position).LengthSquared() / (range * range) );

                if ( (value >= SCENT_MAP_SKIP) && (ScentBlocked( point, source.position ) == false) )
                {
                    total += value;
                }
            }

            float& shown = m_scentPoints[(size_t)(row * columns + column)];
            shown = fresh ? total : (shown + SCENT_MAP_FOLLOW * (total - shown));
        }
    }

    // Squares with the colours of their corners, the GPU blends between them
    auto colorAt = [this, columns]( const int column, const int row )
    {
        const float value = m_scentPoints[(size_t)(row * columns + column)];
        const float shown = std::clamp( value / SCENT_SHOWN_FULL, 0.0F, 1.0F );
        return sf::Color( 60, 230, 60, (uint8_t)(90.0F * shown) );
    };

    for ( int row = 0; row + 1 < rows; row++ )
    {
        for ( int column = 0; column + 1 < columns; column++ )
        {
            const sf::Color ca = colorAt( column    , row     );
            const sf::Color cb = colorAt( column + 1, row     );
            const sf::Color cc = colorAt( column + 1, row + 1 );
            const sf::Color cd = colorAt( column    , row + 1 );

            if ( (ca.a == 0U) && (cb.a == 0U) && (cc.a == 0U) && (cd.a == 0U) )
            {
                continue;
            }

            const float        x = low.x + (float)column * SCENT_MAP_CELL;
            const float        y = low.y + (float)row    * SCENT_MAP_CELL;
            const sf::Vector2f a( x, y );
            const sf::Vector2f b( x + SCENT_MAP_CELL, y );
            const sf::Vector2f c( x + SCENT_MAP_CELL, y + SCENT_MAP_CELL );
            const sf::Vector2f d( x, y + SCENT_MAP_CELL );

            m_scentField.append( { a, ca } );
            m_scentField.append( { b, cb } );
            m_scentField.append( { c, cc } );
            m_scentField.append( { a, ca } );
            m_scentField.append( { c, cc } );
            m_scentField.append( { d, cd } );
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::synchronize()
{
    for ( b2Body* BodyIterator = m_World.GetBodyList(); BodyIterator != nullptr; BodyIterator = BodyIterator->GetNext() )
    {
        PhysicsBody*  physicsBody  = static_cast<PhysicsBody*>( BodyIterator->GetUserData() );

        if ( (PhysicsBody*)nullptr != physicsBody )
        {
            physicsBody->synchronize(*BodyIterator);
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityShell* World::MouseDown(const float x, const float y)
{
    EntityShell* picked = nullptr;

    // Called on press events only, a new press ends any drag still going
    if ( m_MouseJoint )
    {
        m_World.DestroyJoint( m_MouseJoint );
        m_MouseJoint = nullptr;
    }

    b2Body* body = GetBodyAtMouse( x/PhysicsBody::sDescriptor::PIXELS_IN_METER, y/PhysicsBody::sDescriptor::PIXELS_IN_METER );

    if ( (b2Body*)nullptr != body )
    {
        EntityShell* entShell = static_cast<EntityShell*>( body->GetUserData() );

        if ( (EntityShell*)nullptr != entShell )
        {
            b2Vec2 locationWorld = b2Vec2(x/PhysicsBody::sDescriptor::PIXELS_IN_METER, y/PhysicsBody::sDescriptor::PIXELS_IN_METER);

            m_JointDef.bodyB    = body;
            m_JointDef.maxForce = 1000.0f * body->GetMass();
            m_JointDef.target   = locationWorld;
            m_MouseJoint        = (b2MouseJoint*)m_World.CreateJoint( &m_JointDef );

            entShell->Selection().Select();

            body->SetAwake( true );

            picked = entShell;
        }
    }

    return picked;
}

/*****************************************************************************/
/**
  * @brief Solid fixtures near the place: the box around the circle finds the
  *        candidates, the distance to their shape decides
 **
******************************************************************************/
bool World::IsFree(const float x, const float y, const float radius) const
{
    class SolidCallback : public b2QueryCallback
    {
    public:
        SolidCallback( const b2Vec2& center, const float radius ) :
            m_center( center ),
            m_radius( radius ),
            m_found( false )
        {
        }

        bool ReportFixture( b2Fixture* fixture ) override
        {
            if ( fixture->IsSensor() == true )
            {
                return true;
            }

            b2CircleShape probe;
            probe.m_radius = m_radius;

            b2Transform probeTransform;
            probeTransform.Set( m_center, 0.0F );

            if ( b2TestOverlap( &probe, 0, fixture->GetShape(), 0, probeTransform, fixture->GetBody()->GetTransform() ) )
            {
                m_found = true;
                return false; // one is enough
            }
            return true;
        }

        bool Found() const { return m_found; }

    private:
        b2Vec2 m_center;
        float  m_radius;
        bool   m_found;
    };

    const b2Vec2 center = PhysicsBody::sDescriptor::Pixels2Meters( b2Vec2( x, y ) );
    const float  r      = radius * PhysicsBody::sDescriptor::METER_IN_PIXELS;

    b2AABB box;
    box.lowerBound.Set( center.x - r, center.y - r );
    box.upperBound.Set( center.x + r, center.y + r );

    SolidCallback callback( center, r );
    m_World.QueryAABB( &callback, box );

    return ( callback.Found() == false );
}

/*****************************************************************************/
/**
  * @brief Creatures in the box around the circle, the nearest center inside it
 **
******************************************************************************/
bool World::NearestCreature(const float x, const float y, const float radius, sf::Vector2f& position) const
{
    class CreatureCallback : public b2QueryCallback
    {
    public:
        CreatureCallback( const b2Vec2& center, const float radius ) :
            m_center( center ),
            m_best( radius * radius ),
            m_found( false )
        {
        }

        bool ReportFixture( b2Fixture* fixture ) override
        {
            const b2Body* body = fixture->GetBody();

            if ( dynamic_cast<const EntityShell*>( static_cast<const PhysicsBody*>( body->GetUserData() ) ) != nullptr )
            {
                const float distance = (body->GetPosition() - m_center).LengthSquared();

                if ( distance < m_best )
                {
                    m_best     = distance;
                    m_position = body->GetPosition();
                    m_found    = true;
                }
            }
            return true;
        }

        bool   Found() const { return m_found; }
        b2Vec2 Position() const { return m_position; }

    private:
        b2Vec2 m_center;
        b2Vec2 m_position;
        float  m_best;
        bool   m_found;
    };

    const b2Vec2 center = PhysicsBody::sDescriptor::Pixels2Meters( b2Vec2( x, y ) );
    const float  r      = radius * PhysicsBody::sDescriptor::METER_IN_PIXELS;

    b2AABB box;
    box.lowerBound.Set( center.x - r, center.y - r );
    box.upperBound.Set( center.x + r, center.y + r );

    CreatureCallback callback( center, r );
    m_World.QueryAABB( &callback, box );

    if ( callback.Found() == false )
    {
        return false;
    }

    position = PhysicsBody::sDescriptor::Meters2SFMLPixels( callback.Position() );
    return true;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::MouseUp(const float x, const float y)
{
    if ( m_MouseJoint )
    {
        m_World.DestroyJoint( m_MouseJoint );
        m_MouseJoint = NULL;
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::MouseMove(const float x, const float y)
{
    if ( m_MouseJoint )
    {
        b2Vec2 locationWorld = b2Vec2(x/PhysicsBody::sDescriptor::PIXELS_IN_METER, y/PhysicsBody::sDescriptor::PIXELS_IN_METER);
        m_MouseJoint->SetTarget( locationWorld );
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
b2Body* World::GetBodyAtMouse(const float x, const float y)
{
   b2Vec2 mouseV2;
   mouseV2.Set(x,y);

   // small box:
   b2AABB aabb = b2AABB();
   aabb.lowerBound.Set(x -0.001, y - 0.001);
   aabb.upperBound.Set(x +0.001, y + 0.001);

   // Query the world for overlapping shapes.
   QueryCallback callback(mouseV2);
   m_World.QueryAABB(&callback, aabb);

   if ( callback.m_fixture )
   {
        return callback.m_fixture->GetBody();
   }

   return nullptr;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void World::CalculateRays()
{
    // Body list is read on one thread, ray casts only read the world and run in parallel
    std::vector<b2Body*> creatures;

    for ( b2Body* BodyIterator = m_World.GetBodyList(); BodyIterator != nullptr; BodyIterator = BodyIterator->GetNext() )
    {
        if ( (BodyIterator->GetType() == b2_dynamicBody) &&
             (dynamic_cast<Entity*>( static_cast<PhysicsBody*>( BodyIterator->GetUserData() ) ) != nullptr) )
        {
            creatures.push_back( BodyIterator );
        }
    }

    const bool parallel = m_parallel || ((int)creatures.size() >= SENSES_PARALLEL_CREATURES);

    #pragma omp parallel for schedule(dynamic, 1) if(parallel)
    for ( int c = 0; c < (int)creatures.size(); c++ )
    {
        Entity* entity = static_cast<Entity*>( creatures[c]->GetUserData() );
        entity->Vision().CastRays(m_World, entity->GetPhysicalPoint());
    }

    CalculateScent( creatures, parallel );
}

/*****************************************************************************/
/**
  * @brief Every active energy source spreads a scent falling with distance,
  *        creatures sense it at two points in front of them
 **
******************************************************************************/
void World::CollectScentSources( std::vector<ScentSource>& sources ) const
{
    sources.clear();

    for ( const b2Body* BodyIterator = m_World.GetBodyList(); BodyIterator != nullptr; BodyIterator = BodyIterator->GetNext() )
    {
        // Energy points, fruit and critters, fruit and critters move
        const PhysicsBody* source = static_cast<const PhysicsBody*>( BodyIterator->GetUserData() );

        if ( ((const PhysicsBody*)nullptr != source) && (source->ScentStrength() > 0.0F) )
        {
            sources.push_back( { PhysicsBody::sDescriptor::Meters2Pixels( BodyIterator->GetPosition() ), source->ScentStrength() } );
        }
    }
}

/*****************************************************************************/
/**
  * @brief One ray between the places, a wall or a moving part stops the scent
 **
******************************************************************************/
bool World::ScentBlocked( const b2Vec2& from, const b2Vec2& to ) const
{
    if ( (bool)ScentBlockedByWalls.GetConstValue() == false )
    {
        return false;
    }

    const b2Vec2 a = PhysicsBody::sDescriptor::Pixels2Meters( from );
    const b2Vec2 b = PhysicsBody::sDescriptor::Pixels2Meters( to );

    if ( (b - a).LengthSquared() <= b2_epsilon )
    {
        return false;
    }

    WallBlockCallback wallCheck;
    m_World.RayCast( &wallCheck, a, b );
    return wallCheck.IsBlocked();
}

/*****************************************************************************/
/**
  * @brief Every active energy source spreads a scent falling with distance,
  *        creatures sense it at two points in front of them
 **
******************************************************************************/
void World::CalculateScent( const std::vector<b2Body*>& creatures, const bool parallel )
{
    std::vector<ScentSource> sources;
    CollectScentSources( sources );

    static const float DEGTORAD         = 0.0174532925199432957F;
    static const float SCENT_NEGLIGIBLE = 0.0001F; // about 3x Range away

    // Sources are only read, every creature writes its own scent
    #pragma omp parallel for schedule(dynamic, 1) if(parallel)
    for ( int c = 0; c < (int)creatures.size(); c++ )
    {
        const b2Body* BodyIterator = creatures[c];
        Entity*       entity       = static_cast<Entity*>( BodyIterator->GetUserData() );

        EntityScent& scent = entity->Scent();

        const float  range    = std::max( (float)scent.Range, 1.0F );
        const float  distance = (float)scent.SensorDistance;
        const float  spread   = (float)scent.SensorAngle * DEGTORAD;
        const float  heading  = -BodyIterator->GetAngle(); // same convention as the motion
        const b2Vec2 center   = PhysicsBody::sDescriptor::Meters2Pixels( BodyIterator->GetPosition() );

        const b2Vec2 sensorLeft ( center.x + distance * std::sin( heading + spread ), center.y + distance * std::cos( heading + spread ) );
        const b2Vec2 sensorRight( center.x + distance * std::sin( heading - spread ), center.y + distance * std::cos( heading - spread ) );

        float left  = 0.0F;
        float right = 0.0F;

        for ( const ScentSource& source : sources )
        {
            const b2Vec2 dl = sensorLeft  - source.position;
            const b2Vec2 dr = sensorRight - source.position;

            const float scentLeft  = source.strength * std::exp( -dl.LengthSquared() / (range * range) );
            const float scentRight = source.strength * std::exp( -dr.LengthSquared() / (range * range) );

            // Too weak to matter, no need to check for walls
            if ( (scentLeft + scentRight) < SCENT_NEGLIGIBLE )
            {
                continue;
            }

            // One ray from the body center to the source, a wall in between stops the scent
            if ( ScentBlocked( center, source.position ) == true )
            {
                continue;
            }

            left  += scentLeft;
            right += scentRight;
        }

        scent.SetScent( left, right );
        scent.SetSensorPoints( sensorLeft, sensorRight );
    }
}
