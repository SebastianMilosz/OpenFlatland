#include "environment_zones.hpp"
#include "entity_factory.hpp"

#include <utilities/LoggerUtilities.h>

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentZones::EnvironmentZones( const std::string& name, ObjectNode* parent ) :
    ObjectContainer( name, parent ),
    Enabled       ( this, "Enabled"       , true , cPropertyInfo().Kind( KIND_LOGIC  ).Description("Zones on: richer food and more danger in the higher levels") ),
    DrawZones     ( this, "DrawZones"     , true , cPropertyInfo().Kind( KIND_LOGIC  ).Description("Tint the floor by level and draw the zone borders") ),
    FoodScale     ( this, "FoodScale"     , 1.6F , cPropertyInfo().Kind( KIND_REAL   ).Description("Energy of a meal multiplied by this for every level") ),
    HazardCoverage( this, "HazardCoverage", 0.03F, cPropertyInfo().Kind( KIND_REAL   ).Description("Part of a level 1 zone covered by hazards, level 0 has none") ),
    HazardGrowth  ( this, "HazardGrowth"  , 1.8F , cPropertyInfo().Kind( KIND_REAL   ).Description("Hazard coverage multiplied by this for every level higher") ),
    HazardDamage  ( this, "HazardDamage"  , 3.0F , cPropertyInfo().Kind( KIND_REAL   ).Description("Energy drained per step inside a hazard of level 1") ),
    DamageScale   ( this, "DamageScale"   , 1.0F , cPropertyInfo().Kind( KIND_REAL   ).Description("Hazard damage multiplied by this for every level higher, 1 = the same damage everywhere (only the number of hazards grows)") ),
    HazardRadius  ( this, "HazardRadius"  , 30   , cPropertyInfo().Kind( KIND_NUMBER ).Description("Hazard size, pixels") ),
    HazardLifetime( this, "HazardLifetime", 1800 , cPropertyInfo().Kind( KIND_NUMBER ).Description("Steps a hazard stays before it moves inside its zone (+-50%), 0 = never moves") ),
    HazardsDrift  ( this, "HazardsDrift"  , false, cPropertyInfo().Kind( KIND_LOGIC  ).Description("Hazards are solid bodies that wander slowly inside their zone, otherwise still areas that jump now and then") ),
    DriftSpeed    ( this, "DriftSpeed"    , 0.7F , cPropertyInfo().Kind( KIND_REAL   ).Description("Speed of a drifting hazard [m/s], creatures run 2") ),
    DriftRadius   ( this, "DriftRadius"   , 14   , cPropertyInfo().Kind( KIND_NUMBER ).Description("Size of a drifting hazard [px], creatures have 15") ),
    m_generator( std::chrono::system_clock::now().time_since_epoch().count() ),
    m_signature( 0U ),
    m_overlay( sf::PrimitiveType::Triangles ),
    m_outlines( sf::PrimitiveType::Lines )
{
}

/*****************************************************************************/
/**
  * @brief Recreates shapes stored in the configuration file
 **
******************************************************************************/
smart_ptr<codeframe::Object> EnvironmentZones::Create(
                                                     const std::string& className,
                                                     const std::string& objName,
                                                     const std::vector<codeframe::VariantValue>& params
                                                    )
{
    if ( className == "ZoneShape" )
    {
        smart_ptr<ZoneShape> obj = smart_ptr<ZoneShape>( new ZoneShape( objName, 1, "" ) );
        (void)InsertObject( obj );
        return obj;
    }

    return smart_ptr<codeframe::Object>();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<ZoneShape> EnvironmentZones::CreateShape( const sf::Vector2f& center, const int level )
{
    static const float HALF = 120.0F;

    const std::vector<sf::Vector2f> corners =
    {
        { center.x - HALF, center.y - HALF }, { center.x + HALF, center.y - HALF },
        { center.x + HALF, center.y + HALF }, { center.x - HALF, center.y + HALF }
    };

    smart_ptr<ZoneShape> obj = smart_ptr<ZoneShape>( new ZoneShape( "zone", level, ZoneShape::ToText( corners ) ) );
    (void)InsertObject( obj );
    return obj;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<ZoneShape> EnvironmentZones::GetShape( const unsigned int index )
{
    return smart_dynamic_pointer_cast<ZoneShape>( Get( (int)index ) );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t EnvironmentZones::LevelOfShape( const ZoneShape& shape ) const
{
    return (uint32_t)std::clamp( shape.Level.GetConstValue(), 0, (int)LEVELS_MAX - 1 );
}

/*****************************************************************************/
/**
  * @brief Valid shapes, the container gives its children only to a non const caller
 **
******************************************************************************/
std::vector<EnvironmentZones::ShapeInfo> EnvironmentZones::Shapes() const
{
    EnvironmentZones&      self = const_cast<EnvironmentZones&>( *this );
    std::vector<ShapeInfo> shapes;

    for (unsigned int n = 0U; n < Count(); n++)
    {
        smart_ptr<ZoneShape> shape = self.GetShape( n );

        if (smart_ptr_isValid( shape ) && shape->IsValid())
        {
            shapes.push_back( { shape, LevelOfShape( *shape ), std::max( shape->Hazards.GetConstValue(), 0.0F ), shape->Area() } );
        }
    }
    return shapes;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t EnvironmentZones::Zones() const
{
    uint32_t highest = 0U;

    for (const ShapeInfo& info : m_shapes)
    {
        highest = std::max( highest, info.level );
    }
    return highest + 1U;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
uint32_t EnvironmentZones::ZoneOf( const float x, const float y ) const
{
    if (Enabled.GetConstValue() == false)
    {
        return 0U;
    }

    uint32_t level = 0U;

    for (const ShapeInfo& info : m_shapes)
    {
        if ((info.level > level) && info.shape->Contains( x, y ))
        {
            level = info.level;
        }
    }
    return level;
}

/*****************************************************************************/
/**
  * @brief base * scale^(level - 1), level 1 has the base value, level 0 nothing
 **
******************************************************************************/
float EnvironmentZones::LevelScale( const float base, const float scale, const uint32_t level ) const
{
    return (level == 0U) ? 0.0F : base * std::pow( std::max( scale, 0.0F ), (float)(level - 1U) );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
float EnvironmentZones::FoodFactor( const float x, const float y ) const
{
    return std::pow( std::max( FoodScale.GetConstValue(), 0.0F ), (float)ZoneOf( x, y ) );
}

/*****************************************************************************/
/**
  * @brief Inside the shape and of its level (not under a higher shape)
 **
******************************************************************************/
bool EnvironmentZones::RandomPointInShape( const ZoneShape& shape, const uint32_t level, std::mt19937& generator, codeframe::Point2D<int>& point ) const
{
    static const int TRIES = 200;

    const sf::FloatRect bounds = shape.Bounds();
    std::uniform_real_distribution<float> posX( bounds.position.x, bounds.position.x + bounds.size.x );
    std::uniform_real_distribution<float> posY( bounds.position.y, bounds.position.y + bounds.size.y );

    for (int n = 0; n < TRIES; n++)
    {
        const float x = posX( generator );
        const float y = posY( generator );

        if (shape.Contains( x, y ) && (ZoneOf( x, y ) == level))
        {
            point = Point2D<int>( (int)std::lround( x ), (int)std::lround( y ) );
            return true;
        }
    }
    return false;
}

/*****************************************************************************/
/**
  * @brief A shape is picked by its area, then a place inside it
 **
******************************************************************************/
bool EnvironmentZones::RandomPointInside( std::mt19937& generator, codeframe::Point2D<int>& point ) const
{
    const std::vector<ShapeInfo>& shapes = m_shapes;
    float                        total  = 0.0F;

    for (const ShapeInfo& info : shapes)
    {
        total += info.area;
    }

    if (total <= 0.0F)
    {
        return false;
    }

    std::uniform_real_distribution<float> pick( 0.0F, total );
    float                                 at = pick( generator );

    for (const ShapeInfo& info : shapes)
    {
        at -= info.area;

        if (at <= 0.0F)
        {
            return RandomPointInShape( *info.shape, info.level, generator, point );
        }
    }
    return false;
}

/*****************************************************************************/
/**
  * @brief A shape of the level is picked by its area, then a place inside it
 **
******************************************************************************/
bool EnvironmentZones::RandomPointOfLevel( const uint32_t level, std::mt19937& generator, codeframe::Point2D<int>& point ) const
{
    float total = 0.0F;

    for (const ShapeInfo& info : m_shapes)
    {
        total += (info.level == level) ? info.area : 0.0F;
    }

    if ((Enabled.GetConstValue() == false) || (total <= 0.0F))
    {
        return false;
    }

    std::uniform_real_distribution<float> pick( 0.0F, total );
    float                                 at = pick( generator );

    for (const ShapeInfo& info : m_shapes)
    {
        if (info.level != level)
        {
            continue;
        }

        at -= info.area;

        if (at <= 0.0F)
        {
            return RandomPointInShape( *info.shape, info.level, generator, point );
        }
    }
    return false;
}

/*****************************************************************************/
/**
  * @brief Hazards do not all move in the same step
 **
******************************************************************************/
int EnvironmentZones::RandomLife()
{
    const int lifetime = (int)HazardLifetime;

    if (lifetime <= 0)
    {
        return 0;
    }

    std::uniform_int_distribution<int> life( std::max( lifetime / 2, 1 ), lifetime + lifetime / 2 );
    return life( m_generator );
}

/*****************************************************************************/
/**
  * @brief Shapes and the hazard settings, a change places all hazards again
 **
******************************************************************************/
uint64_t EnvironmentZones::Signature() const
{
    uint64_t hash = 1469598103934665603ULL;
    auto mix = [&hash]( const uint64_t value )
    {
        hash = (hash ^ value) * 1099511628211ULL;
    };

    for (const ShapeInfo& info : m_shapes)
    {
        mix( info.level );
        mix( (uint64_t)std::lround( info.hazards * 100000.0F ) );
        for (const sf::Vector2f& corner : info.shape->GetCorners())
        {
            mix( (uint64_t)(int64_t)corner.x );
            mix( (uint64_t)(int64_t)corner.y );
        }
    }

    mix( (uint64_t)HazardRadius.GetConstValue() );
    mix( (uint64_t)HazardsDrift.GetConstValue() );
    mix( (uint64_t)DriftRadius.GetConstValue() );
    mix( (uint64_t)std::lround( HazardCoverage.GetConstValue() * 100000.0F ) );
    mix( (uint64_t)std::lround( HazardGrowth.GetConstValue() * 100000.0F ) );
    return hash;
}

/*****************************************************************************/
/**
  * @brief Floor tint by level on a grid, green (level 0), blue (level 1) to
  *        red (highest), borders of every shape in its level colour
 **
******************************************************************************/
void EnvironmentZones::BuildOverlay()
{
    m_overlay.clear();
    m_outlines.clear();

    const std::vector<ShapeInfo>& shapes  = m_shapes;
    const uint32_t               highest = std::max( Zones() - 1U, 1U );

    auto levelColor = [highest]( const uint32_t level, const uint8_t alpha )
    {
        if (level == 0U)
        {
            return sf::Color( 60, 200, 90, alpha );
        }

        const float danger = (highest > 1U) ? (float)(level - 1U) / (float)(highest - 1U) : 1.0F;
        return sf::Color( (uint8_t)(60.0F + 195.0F * danger), (uint8_t)(90.0F * (1.0F - danger)),
                          (uint8_t)(200.0F * (1.0F - danger)), alpha );
    };

    if (shapes.empty())
    {
        return;
    }

    float left   = shapes[0].shape->Bounds().position.x;
    float top    = shapes[0].shape->Bounds().position.y;
    float right  = left;
    float bottom = top;

    for (const ShapeInfo& info : shapes)
    {
        const sf::FloatRect b = info.shape->Bounds();
        left   = std::min( left  , b.position.x );
        top    = std::min( top   , b.position.y );
        right  = std::max( right , b.position.x + b.size.x );
        bottom = std::max( bottom, b.position.y + b.size.y );
    }

    const float cell = std::max( CELL_SIZE, std::sqrt( ((right - left) * (bottom - top)) / (float)CELLS_MAX ) );
    const int   cols = (int)std::ceil( (right - left) / cell );
    const int   rows = (int)std::ceil( (bottom - top) / cell );

    // Cells of one level next to each other in a row are one rectangle, a few
    // hundred rectangles instead of tens of thousands of cells
    static const int OUTSIDE = -1;

    auto appendRun = [this, &levelColor, highest, cell]( const float x1, const float x2, const float y, const int level )
    {
        const sf::Color color = levelColor( (uint32_t)level, (uint8_t)(18U + 24U * (uint32_t)level / highest) );

        m_overlay.append( sf::Vertex{ { x1, y        }, color } );
        m_overlay.append( sf::Vertex{ { x2, y        }, color } );
        m_overlay.append( sf::Vertex{ { x2, y + cell }, color } );
        m_overlay.append( sf::Vertex{ { x1, y        }, color } );
        m_overlay.append( sf::Vertex{ { x2, y + cell }, color } );
        m_overlay.append( sf::Vertex{ { x1, y + cell }, color } );
    };

    for (int row = 0; row < rows; row++)
    {
        const float y        = top + (float)row * cell;
        int         runLevel = OUTSIDE;
        float       runStart = left;

        for (int col = 0; col <= cols; col++)
        {
            const float x     = left + (float)col * cell;
            int         level = OUTSIDE;

            for (const ShapeInfo& info : shapes)
            {
                if ((col < cols) && info.shape->Contains( x + 0.5F * cell, y + 0.5F * cell ))
                {
                    level = std::max( level, (int)info.level );
                }
            }

            if (level != runLevel)
            {
                if (runLevel != OUTSIDE)
                {
                    appendRun( runStart, x, y, runLevel );
                }
                runLevel = level;
                runStart = x;
            }
        }
    }

    for (const ShapeInfo& info : shapes)
    {
        const std::vector<sf::Vector2f>& corners = info.shape->GetCorners();
        const sf::Color                  color   = levelColor( info.level, 150U );

        for (size_t i = 0U; i < corners.size(); i++)
        {
            m_outlines.append( sf::Vertex{ corners[i], color } );
            m_outlines.append( sf::Vertex{ corners[(i + 1U) % corners.size()], color } );
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentZones::AddHazard( const size_t shapeIndex, const ShapeInfo& info )
{
    Point2D<int> position;

    if (RandomPointInShape( *info.shape, info.level, m_generator, position ) == false)
    {
        return; // shape covered by a higher one
    }

    const bool  drifting = (bool)HazardsDrift;
    const float radius   = (float)std::max( drifting ? (int)DriftRadius : (int)HazardRadius, 1 );

    smart_ptr<Hazard> hazard = smart_ptr<Hazard>( new Hazard( "hazard", position, radius, info.level, drifting ) );
    hazard->SetLifeSteps( RandomLife() );
    m_hazards.push_back( { hazard, shapeIndex } );
    signalElementAdd.Emit( hazard );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentZones::RemoveAllHazards()
{
    while (m_hazards.empty() == false)
    {
        signalElementDel.Emit( m_hazards.back().hazard );
        m_hazards.pop_back();
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentZones::CountCreatures( EntityFactory& creatures )
{
    m_creatureCounts.assign( Zones(), 0U );

    for (unsigned int n = 0U; n < creatures.Count(); n++)
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( creatures.Get( n ) );

        if ((smart_ptr_isValid( entity ) == false) || ((const b2Body*)nullptr == entity->GetDescriptor().Body))
        {
            continue;
        }

        const b2Vec2   position = PhysicsBody::sDescriptor::Meters2Pixels( entity->GetDescriptor().Body->GetPosition() );
        const uint32_t level    = std::min( ZoneOf( position.x, position.y ), (uint32_t)m_creatureCounts.size() - 1U );
        m_creatureCounts[level]++;
    }
}

/*****************************************************************************/
/**
  * @brief Shapes read again. Changed shapes or settings: tint and hazards again
 **
******************************************************************************/
void EnvironmentZones::Refresh()
{
    m_shapes = Shapes();

    if ((bool)Enabled == false)
    {
        RemoveAllHazards();
        m_signature = 0U;
        return;
    }

    const uint64_t signature = Signature();

    if (signature == m_signature)
    {
        return;
    }

    RemoveAllHazards();
    BuildOverlay();
    m_signature = signature;

    const float radius = (float)std::max( (int)HazardRadius, 1 );
    uint32_t    total  = 0U;

    for (size_t n = 0U; n < m_shapes.size(); n++)
    {
        const ShapeInfo& info     = m_shapes[n];
        const float      coverage = std::min( info.hazards * LevelScale( std::max( (float)HazardCoverage, 0.0F ), (float)HazardGrowth, info.level ), 1.0F );
        const uint32_t   wanted   = (uint32_t)std::lround( coverage * info.area / (3.14159265F * radius * radius) );

        for (uint32_t k = 0U; (k < wanted) && (total < HAZARDS_MAX); k++, total++)
        {
            AddHazard( n, info );
        }
    }

    LOGGER( LOG_INFO << "Zones: " << (int)m_shapes.size() << " shapes, " << (int)Zones() << " levels, " << (int)m_hazards.size() << " hazards" );
}

/*****************************************************************************/
/**
  * @brief Once per step: shapes, creature statistics, hazard damage and moves
 **
******************************************************************************/
void EnvironmentZones::Update( EntityFactory& creatures )
{
    Refresh();
    CountCreatures( creatures );

    for (HazardSlot& slot : m_hazards)
    {
        const uint32_t level = slot.hazard->GetZone();

        slot.hazard->SetDamage( LevelScale( std::max( (float)HazardDamage, 0.0F ), (float)DamageScale, level ) );

        if (slot.hazard->IsDrifting() == true)
        {
            const Point2D<int>& at = slot.hazard->GetPosition();
            slot.hazard->Steer( std::max( (float)DriftSpeed, 0.0F ), ZoneOf( (float)at.X(), (float)at.Y() ) == level, m_generator );
            continue;
        }

        if (((int)HazardLifetime > 0) && (slot.hazard->TickLife() == false) && (slot.shapeIndex < m_shapes.size()))
        {
            Point2D<int> position;

            if (RandomPointInShape( *m_shapes[slot.shapeIndex].shape, level, m_generator, position ))
            {
                slot.hazard->MoveTo( position );
            }
            slot.hazard->SetLifeSteps( RandomLife() );
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnvironmentZones::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    if ((Enabled.GetConstValue() == false) || (DrawZones.GetConstValue() == false))
    {
        return;
    }

    target.draw( m_overlay, states );
    target.draw( m_outlines, states );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
const ZoneShape* EnvironmentZones::ShapeAt( const uint32_t index ) const
{
    return (index < m_shapes.size()) ? smart_ptr_getRaw( m_shapes[index].shape ) : nullptr;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EnvironmentZones::RandomPointInShapeAt( const uint32_t index, std::mt19937& generator, codeframe::Point2D<int>& point ) const
{
    if (index >= m_shapes.size())
    {
        return false;
    }
    return RandomPointInShape( *m_shapes[index].shape, m_shapes[index].level, generator, point );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EnvironmentZones::IsInShapeAt( const uint32_t index, const float x, const float y ) const
{
    if (index >= m_shapes.size())
    {
        return false;
    }
    return m_shapes[index].shape->Contains( x, y ) && (ZoneOf( x, y ) == m_shapes[index].level);
}
